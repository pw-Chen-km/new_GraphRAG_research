import asyncio
import re
import os
import networkx as nx
import json
from collections import defaultdict
from typing import Any, List, Tuple, Dict, Optional

from Core.Graph.GraphBuilderFactory import GraphBuilder
from Core.Common.Logger import logger
from Core.Schema.ChunkSchema import TextChunk
from Core.Schema.EntityRelation import Entity, Relationship
from Core.Prompt import GraphPrompt
from Core.Utils.Display import StatusDisplay
from tqdm import tqdm  # Add tqdm for progress bar

# ==========================================
# 嘗試匯入進階優化模組 (從您的 src.core 結構)
# ==========================================
try:
    from src.core.ssec import SSECPipeline
    from src.core.ssec.ssec_pipeline import SSECNode
    from src.core.e2m.mrse_partitioner import MrSEPartitioner
    from src.core.e2m.structural_hole_detector import StructuralHoleDetector
    from src.core.e2m.graph_repairer import GraphRepairer
    OPTIMIZED_MODULES_AVAILABLE = True
except ImportError as e:
    logger.warning(f"⚠️ OptimizedGraphBuilder: Failed to import advanced modules (src.core.*). Fallback mode might be needed. Error: {e}")
    OPTIMIZED_MODULES_AVAILABLE = False


class OptimizedGraphBuilder(GraphBuilder):
    """
    OptimizedGraphBuilder (Production Version)
    
    This builder implements the full 'KG_SEA' optimization pipeline:
      1. Naive Construction (Standard LLM Extraction)
      2. SSEC Optimization (Semantic Entity Resolution)
      3. MrSE Partitioning (Structural Entropy)
      4. Structural Hole Detection
      5. Graph Repair (Evidence-based Edge Generation)
    """

    async def execute(self, chunks: List[TextChunk], force_rebuild: bool = False) -> nx.Graph:
        """Main execution pipeline."""
        
        # 0. 檢查與初始化
        if not OPTIMIZED_MODULES_AVAILABLE:
            raise ImportError("Required optimization modules (src.core.*) are missing. Please check PYTHONPATH.")

        StatusDisplay.show_processing_status("Optimized Graph", details="Starting 5-Stage Pipeline")

        if not force_rebuild and self.graph is not None:
            logger.info("Using cached graph.")
            return self.graph

        self.graph = nx.Graph()
        # TextChunk implementations may use different attribute names for the
        # originating document id (source_id vs doc_id). Use a safe fallback
        # lookup so this builder works with the project's TextChunk dataclass.
        doc_id = None
        if chunks and len(chunks) > 0:
            first = chunks[0]
            doc_id = getattr(first, 'source_id', None) or getattr(first, 'doc_id', None) or getattr(first, 'chunk_id', None)
        if not doc_id:
            doc_id = "optimized_doc"

        # ==========================================
        # Step 1: Naive Graph Construction (Initial)
        # ==========================================
        # ==========================================
        # Step 1: Naive Graph Construction (Initial)
        # ==========================================
        StatusDisplay.show_processing_status("Stage 1/5", details="Naive Graph Construction")
        
        # Determine path for intermediate naive graph
        naive_graph_path = os.path.join(self.context.workspace.working_dir, "naive_intermediate.graphml")
        
        if not force_rebuild and os.path.exists(naive_graph_path) and os.path.getsize(naive_graph_path) > 0:
            logger.info(f"Loading intermediate naive graph from {naive_graph_path}")
            self.graph = nx.read_graphml(naive_graph_path)
            # Check for node stabilty/conversion if needed? Usually read_graphml gives strings.
        else:
            logger.info("Building initial naive graph from chunks...")
            
            # 使用標準的萃取邏輯建立初始圖
            await self._build_naive_graph(chunks)
            
            # SAVE INTERMEDIATE GRAPH
            logger.info(f"Saving intermediate naive graph to {naive_graph_path}")
            try:
                self._save_graphml(self.graph, naive_graph_path)
            except Exception as e:
                logger.warning(f"Failed to save intermediate graph: {e}")
        
        initial_nodes = self.graph.number_of_nodes()
        initial_edges = self.graph.number_of_edges()
        logger.info(f"Naive graph built: {initial_nodes} nodes, {initial_edges} edges")

        if os.environ.get("ONLY_NAIVE_GRAPH") == "1":
            logger.info("ONLY_NAIVE_GRAPH is set to 1. Early stopping pipeline after naive graph construction.")
            StatusDisplay.show_success(f"Naive Graph Complete. Final: {initial_nodes} nodes, {initial_edges} edges")
            return self.graph

        # ==========================================
        # Step 2: SSEC Optimization (Entity Resolution)
        # ==========================================
        StatusDisplay.show_processing_status("Stage 2/5", details="SSEC Optimization")
        
        # 初始化 SSEC Pipeline (傳入原本的 LLM client)
        ssec = SSECPipeline(llm_client=self.llm)
        
        # SSEC 會直接修改傳入的 graph (In-place modification)
        await ssec.run(self.graph)
        
        # SAVE SSEC REPORT
        ssec_report_path = os.path.join(self.context.workspace.working_dir, "ssec_report.json")
        try:
            ssec.save_report(ssec_report_path)
        except Exception as e:
            logger.warning(f"Failed to save SSEC report: {e}")

        logger.info(f"SSEC complete. Nodes: {initial_nodes} -> {self.graph.number_of_nodes()}")

        # SAVE SSEC INTERMEDIATE GRAPH (For Ablation Study)
        ssec_graph_path = os.path.join(self.context.workspace.working_dir, "ssec_intermediate.graphml")
        try:
            self._save_graphml(self.graph, ssec_graph_path)
            logger.info(f"Saving intermediate SSEC graph to {ssec_graph_path}")
        except Exception as e:
            logger.warning(f"Failed to save SSEC intermediate graph: {e}")

        # ==========================================
        # Step 3: Prepare Embeddings & Context
        # ==========================================
        # 為了後續的結構洞偵測，我們需要最新的節點 Embedding
        # 這裡重新包裝節點並生成 Embedding
        ssec_nodes = {}
        for n, data in self.graph.nodes(data=True):
             ssec_nodes[n] = SSECNode(
                 id=n,
                 name=data.get("entity_name", n),
                 description=data.get("description", ""),
                 neighbors=set() # Neighbors 這裡暫時不需要填，SSEC 內部計算 Embedding 主要靠 name/desc
             )
        
        # 使用 SSEC 的內部方法生成 Embeddings
        # (注意：這裡假設 ssec._generate_embeddings 是公開可用的，或是我們繼承了它)
        if hasattr(ssec, '_generate_embeddings'):
            # 這通常是同步方法，如果是 async 需加 await
            ssec._generate_embeddings(ssec_nodes)
        
        # 轉換成 Detector 需要的格式 {node_id: embedding_list}
        node_embeddings = {}
        for nid, node in ssec_nodes.items():
            if node.desc_emb is not None:
                node_embeddings[nid] = node.desc_emb.tolist()
            elif node.name_emb is not None:
                 node_embeddings[nid] = node.name_emb.tolist()

        # ==========================================
        # Step 4: MrSE Partitioning (Structural Entropy)
        # ==========================================
        StatusDisplay.show_processing_status("Stage 3/5", details="MrSE Partitioning")
        
        partitioner = MrSEPartitioner()
        mrse_tree = partitioner.fit(self.graph)
        
        # 將分群結果寫回 Graph 屬性 (方便視覺化或後續使用)
        # node_heights 隱含了層級資訊
        for node, height in partitioner.node_heights.items():
            if self.graph.has_node(node):
                self.graph.nodes[node]['mrse_height'] = height

        # ==========================================
        # Step 5: Structural Hole Detection
        # ==========================================
        StatusDisplay.show_processing_status("Stage 4/5", details="Structural Hole Detection")
        
        detector = StructuralHoleDetector(self.graph)
        holes = await detector.detect(
            mrse_tree, 
            partitioner.node_heights, 
            node_embeddings,
            sim_threshold=0.7 # 較寬鬆的閾值以捕捉更多潛在連結
        )
        
        logger.info(f"Detected {len(holes)} structural holes.")

        # ==========================================
        # Step 6: Graph Repair
        # ==========================================
        if holes:
            StatusDisplay.show_processing_status("Stage 5/5", details=f"Repairing {min(len(holes), 10)} Holes")
            
            # 建立 Chunk Map 供 Repairer 查找上下文
            # Chunk Schema 通常有 chunk_id 和 content
            chunk_map = {c.chunk_id: c.content for c in chunks}
            
            repairer = GraphRepairer(self.llm, self.graph, chunk_map)
            
            # 修復前 K 個洞 (避免過度消耗 Token)
            repair_results = await repairer.repair(holes, top_k=10)
        else:
            repair_results = []
            logger.info("No structural holes to repair.")

        # SAVE REPAIR REPORT
        repair_report_path = os.path.join(self.context.workspace.working_dir, "repair_report.json")
        try:
            import json
            with open(repair_report_path, 'w', encoding='utf-8') as f:
                json.dump(repair_results, f, indent=2, ensure_ascii=False)
            logger.info(f"Repair report saved to {repair_report_path}")
        except Exception as e:
            logger.warning(f"Failed to save repair report: {e}")

        StatusDisplay.show_success(f"Optimization Complete. Final: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        return self.graph

    async def _build_naive_graph(self, chunks: List[TextChunk]):
        """
        Builds the initial graph using rich Entity/Relation extraction prompts.
        This captures descriptions and types for SSEC optimization.
        """
        partial_graph_path = os.path.join(self.context.workspace.working_dir, "naive_intermediate_partial.graphml")
        logger.info(f"Partial checkpoints will be saved to {partial_graph_path} every 100 chunks.")

        # Concurrency control
        max_concurrent = 4
        try:
            if hasattr(self, "llm") and hasattr(self.llm, "config") and hasattr(self.llm.config, "max_concurrent"):
                max_concurrent = self.llm.config.max_concurrent
        except Exception as e:
            logger.warning(f"Could not retrieve max_concurrent from config, using default {max_concurrent}: {e}")
        
        logger.info(f"Building Naive Graph with Max Concurrency: {max_concurrent}")
        semaphore = asyncio.Semaphore(max_concurrent)
        
        # Shared state for checkpointing
        processed_count = 0
        save_lock = asyncio.Lock()
        
        async def _process_single_chunk(chunk: TextChunk, pbar: tqdm):
            nonlocal processed_count
            async with semaphore:
                try:
                    # 1. Extract records
                    records = await self._extract_records_from_chunk(chunk.content, chunk.chunk_id)

                    # 2. Parse records
                    nodes_to_add, edges_to_add = await self._build_elements_from_records(records, chunk.chunk_id)
                    
                    # 3. Add to NetworkX (Main thread safe in asyncio)
                    for node_name, node_list in nodes_to_add.items():
                        if not node_list: continue
                        entity = node_list[0]
                        if not self.graph.has_node(node_name):
                            desc = entity.description if entity.description.strip() else f"Entity '{node_name}' mentioned in context."
                            self.graph.add_node(
                                node_name, 
                                entity_name=node_name, 
                                entity_type=entity.entity_type, 
                                description=desc,
                                source_ids=[chunk.chunk_id]
                            )
                        else:
                            existing = self.graph.nodes[node_name]
                            if not existing.get("description"):
                                existing["description"] = entity.description

                    for (src, tgt), edge_list in edges_to_add.items():
                        if not edge_list: continue
                        rel = edge_list[0]
                        if not self.graph.has_node(src): self.graph.add_node(src, entity_name=src, description=f"Entity '{src}'", source_ids=[chunk.chunk_id])
                        if not self.graph.has_node(tgt): self.graph.add_node(tgt, entity_name=tgt, description=f"Entity '{tgt}'", source_ids=[chunk.chunk_id])
                        
                        if not self.graph.has_edge(src, tgt):
                            self.graph.add_edge(src, tgt, relation_name=rel.relation_name, description=rel.description, source_ids=[chunk.chunk_id], weight=1.0)
                
                except Exception as e:
                    logger.error(f"Error processing chunk {chunk.chunk_id}: {e}")
                finally:
                    pbar.update(1)
                    processed_count += 1
                    
                    # Checkpoint every 100 chunks
                    if processed_count % 100 == 0:
                        # Quick check to avoid piling up save tasks
                        if not save_lock.locked():
                            asyncio.create_task(_save_checkpoint())

        async def _save_checkpoint():
            async with save_lock:
                try:
                    # write_graphml is blocking, run in executor to keep loop responsive for TQDM
                    await asyncio.to_thread(self._save_graphml, self.graph, partial_graph_path)
                except Exception as e:
                    logger.warning(f"Failed to save checkpoint: {e}")

        # tasks
        max_chunks_env = os.environ.get("MAX_CHUNKS")
        if max_chunks_env and max_chunks_env.isdigit():
            limit = int(max_chunks_env)
            chunks_to_process = chunks[:limit]
            logger.info(f"MAX_CHUNKS limit applied. Only processing {limit} chunks instead of {len(chunks)}.")
        else:
            chunks_to_process = chunks

        pbar = tqdm(total=len(chunks_to_process), desc="Building Naive Graph", unit="chunk", mininterval=1.0)
        tasks = [asyncio.create_task(_process_single_chunk(c, pbar)) for c in chunks_to_process]
        
        await asyncio.gather(*tasks)
        pbar.close()
        
        # Final save
        try:
            self._save_graphml(self.graph, partial_graph_path)
        except:
            pass
    
    def _save_graphml(self, G: nx.Graph, path: str):
        """Helper to save graph by converting list/set attributes to strings for GraphML."""
        H = G.copy()
        for _, data in H.nodes(data=True):
            for key, val in data.items():
                if isinstance(val, (list, set, tuple)):
                    data[key] = ",".join(map(str, val))
        for _, _, data in H.edges(data=True):
            for key, val in data.items():
                if isinstance(val, (list, set, tuple)):
                    data[key] = ",".join(map(str, val))
        nx.write_graphml(H, path)

    async def _extract_records_from_chunk(self, content: str, chunk_id: str) -> List[str]:
        """Similar to RKGraph extraction logic."""
        from Core.Common.Constants import (
            DEFAULT_RECORD_DELIMITER,
            DEFAULT_COMPLETION_DELIMITER,
            DEFAULT_TUPLE_DELIMITER,
            DEFAULT_ENTITY_TYPES
        )
        from Core.Common.Utils import split_string_by_multiple_delimiters
        from Core.Common.Memory import Memory # Added for completeness if needed later
        from Core.Schema.Message import Message
        
        context = {
            "tuple_delimiter": DEFAULT_TUPLE_DELIMITER,
            "record_delimiter": DEFAULT_RECORD_DELIMITER,
            "completion_delimiter": DEFAULT_COMPLETION_DELIMITER,
            "entity_types": ",".join(DEFAULT_ENTITY_TYPES),
            "input_text": content
        }
        
        # Use ENTITY_EXTRACTION (includes description)
        prompt_template = GraphPrompt.ENTITY_EXTRACTION
        prompt = prompt_template.format(**context)
        
        final_result = await self.llm.aask(prompt)
        
        # Simple extraction for Stage 1. If gleaning is needed, it can be added here.
        # But for "naive" base, usually 1 pass is enough or controlled via config.
        return split_string_by_multiple_delimiters(final_result, [
            DEFAULT_RECORD_DELIMITER, DEFAULT_COMPLETION_DELIMITER
        ])

    async def _build_elements_from_records(self, records: List[str], chunk_id: str):
        """Parse records into Entity/Relationship objects."""
        from Core.Common.Constants import DEFAULT_TUPLE_DELIMITER
        from Core.Common.Utils import split_string_by_multiple_delimiters
        import re
        
        maybe_nodes, maybe_edges = defaultdict(list), defaultdict(list)
        for record in records:
            match = re.search(r"\((.*)\)", record)
            if match is None: continue

            record_attributes = split_string_by_multiple_delimiters(match.group(1), [DEFAULT_TUPLE_DELIMITER])
            
            # Try Entity
            entity = await self._handle_single_entity_extraction(record_attributes, chunk_id)
            if entity:
                maybe_nodes[entity.entity_name].append(entity)
                continue
                
            # Try Relationship
            rel = await self._handle_single_relationship_extraction(record_attributes, chunk_id)
            if rel:
                maybe_edges[(rel.src_id, rel.tgt_id)].append(rel)
                
        return maybe_nodes, maybe_edges

    async def _handle_single_entity_extraction(self, attrs: List[str], chunk_id: str) -> Optional[Entity]:
        from Core.Common.Utils import clean_str
        if len(attrs) < 4 or attrs[0].strip('"').lower() != "entity":
            return None
        return Entity(
            entity_name=clean_str(attrs[1]),
            entity_type=clean_str(attrs[2]),
            description=clean_str(attrs[3]),
            source_id=chunk_id
        )

    async def _handle_single_relationship_extraction(self, attrs: List[str], chunk_id: str) -> Optional[Relationship]:
        from Core.Common.Utils import clean_str, is_float_regex
        if len(attrs) < 5 or attrs[0].strip('"').lower() != "relationship":
            return None
        return Relationship(
            src_id=clean_str(attrs[1]),
            tgt_id=clean_str(attrs[2]),
            relation_name="", # Placeholder
            description=clean_str(attrs[3]),
            weight=float(attrs[4]) if is_float_regex(attrs[4]) else 1.0,
            source_id=chunk_id
        )

    async def _named_entity_recognition(self, text: str) -> List[str]:
        """Deprecated in favor of rich extraction, kept for ABC compatibility."""
        return []

    async def _openie_extraction(self, text: str, entities: List[str]) -> List[tuple]:
        """Deprecated in favor of rich extraction, kept for ABC compatibility."""
        return []

    # 滿足 ABC 的空實作
    async def _build_graph(self, chunks: List[TextChunk]) -> Any:
        return await self.execute(chunks)

    async def _extract_entities_relations(self, chunk: TextChunk) -> tuple:
        return [], []


# Auto-register with GraphBuilderFactory so this builder is available
# without requiring a separate plugin folder. This mirrors the
# registration pattern used elsewhere but keeps the builder self-contained.
try:
    from Core.Graph.GraphBuilderFactory import GraphBuilderFactory, GraphType
    GraphBuilderFactory.register_builder(GraphType.OPTIMIZED, OptimizedGraphBuilder)
    logger.info("OptimizedGraphBuilder: registered with GraphBuilderFactory")
except Exception as e:
    # Log but do not raise; main.py imports modules in try/except and
    # the engine will fall back to defaults if registration fails.
    try:
        logger.exception(f"OptimizedGraphBuilder: failed to register builder: {e}")
    except Exception:
        print(f"OptimizedGraphBuilder: failed to register builder: {e}")