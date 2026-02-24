"""
Rich Knowledge Graph Implementation
"""
import asyncio
import json
import re
import os
from tqdm import tqdm
from collections import defaultdict
from typing import List, Any, Union

from src.core.graph.base_graph import BaseGraph
from src.core.graph.storage import NetworkXStorage
from src.core.common.logger import logger
from src.core.common.utils import clean_str, split_string_by_multiple_delimiters, repair_json


from src.core.common.schema import TextChunk, Entity, Relationship
from src.core.common.constants import DEFAULT_TUPLE_DELIMITER
from src.core.prompt.graph_prompt import GraphPrompt

class RKGraph(BaseGraph):
    def __init__(self, config, llm, ontology=None):
        super().__init__(config, llm)
        self._graph = NetworkXStorage()
        self._ontology = ontology or {
            "entity_types": ["entity"],
            "relation_types": ["related_to"]
        }

    async def _build_graph(self, chunk_list: List[TextChunk]):
        try:
            # Use tqdm to show progress for chunk processing
            # Use semaphore to limit sub-tasks
            # Use the LLM's config directly to ensure we have the user-updated value
            max_concurrent = getattr(self.llm.config, 'max_concurrent', 5)
            
            from datetime import datetime
            timestamp = datetime.now().strftime('%H:%M:%S')
            if os.path.exists("debug_progress.txt"):
                with open("debug_progress.txt", "a") as logf:
                    logf.write(f"  [Graph] [{timestamp}] _build_graph using max_concurrent={max_concurrent}\n")
            
            sem = asyncio.Semaphore(max_concurrent)
            
            async def limited_extract(chunk):
                async with sem:
                    return await self._extract_entity_relationship(chunk)

            # Create tasks with semaphore
            tasks = [limited_extract(chunk) for chunk in chunk_list]
            
            elements = []
            for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Extracting Entities"):
                result = await f
                elements.append(result)
            
            # Merge and upsert elements to storage
            for nodes, edges in elements:
                for node_name, node_list in nodes.items():
                    if not node_list:
                        continue
                        
                    # Check if node exists to merge source_ids
                    existing_node = await self._graph.get_node(node_name)
                    
                    # Prepare new node data
                    new_node_data = node_list[0].to_dict()
                    # Ensure source_id is a list
                    if "source_id" in new_node_data:
                        new_node_data["source_ids"] = [new_node_data.pop("source_id")]
                    
                    if existing_node:
                        # Merge source_ids
                        existing_sources = existing_node.get("source_ids", [])
                        if "source_id" in existing_node: # Handle legacy nodes
                             existing_sources.append(existing_node["source_id"])
                        
                        # Add new sources if not present
                        for src in new_node_data.get("source_ids", []):
                            if src not in existing_sources:
                                existing_sources.append(src)
                        
                        new_node_data["source_ids"] = existing_sources
                        # Preserve other existing fields if needed, or overwrite with new extraction?
                        # For now, we overwrite description/type with the latest extraction 
                        # but keep the accumulated sources.
                        
                    await self._graph.upsert_node(node_name, new_node_data)
                
                for edge_key, edge_list in edges.items():
                    if edge_list:
                        # Check if edge exists to merge source_ids
                        src_id = edge_list[0].src_id
                        tgt_id = edge_list[0].tgt_id
                        existing_edge = await self._graph.get_edge(src_id, tgt_id)
                        
                        # Prepare new edge data
                        new_edge_data = edge_list[0].to_dict()
                        if "source_id" in new_edge_data:
                            new_edge_data["source_ids"] = [new_edge_data.pop("source_id")]
                        
                        if existing_edge:
                            # Merge source_ids
                            existing_sources = existing_edge.get("source_ids", [])
                            if "source_id" in existing_edge:
                                 existing_sources.append(existing_edge["source_id"])
                            
                            for src in new_edge_data.get("source_ids", []):
                                if src not in existing_sources:
                                    existing_sources.append(src)
                            
                            new_edge_data["source_ids"] = existing_sources
                        
                        await self._graph.upsert_edge(src_id, tgt_id, new_edge_data)

            # Return statistics
            return {
                "nodes_created": await self._graph.get_node_count(), # Assuming simple count
                "chunks_processed": len(chunk_list),
                "raw_elements": len(elements)
            }
                        
        except Exception as e:
            logger.exception(f"Error building graph: {e}")
            return {"error": str(e)}

    async def _extract_entity_relationship(self, chunk: TextChunk):
        records = await self._extract_records_from_chunk(chunk)
        return await self._build_graph_from_records(records, chunk.chunk_id)

    async def _extract_records_from_chunk(self, chunk: TextChunk) -> List[str]:
        # JSON Schema extraction logic
        entity_types_str = ", ".join(self._ontology["entity_types"])
        relation_types_str = ", ".join(self._ontology["relation_types"])
        
        prompt = GraphPrompt.ENTITY_EXTRACTION_V3_JSON.format(
            entity_types=entity_types_str,
            relation_types=relation_types_str,
            input_text=chunk.content
        )
        
        schema = {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "type": {"type": "string"},
                            "description": {"type": "string"},
                            "evidence": {"type": "string"},
                            "confidence": {"type": "integer"}
                        },
                        "required": ["name", "type", "description", "evidence", "confidence"]
                    }
                },
                "relations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source": {"type": "string"},
                            "target": {"type": "string"},
                            "type": {"type": "string"},
                            "description": {"type": "string"},
                            "evidence": {"type": "string"},
                            "confidence": {"type": "integer"}
                        },
                        "required": ["source", "target", "type", "description", "evidence", "confidence"]
                    }
                }
            },
            "required": ["entities", "relations"]
        }
        
        try:
            from datetime import datetime
            logger.info(f"Processing chunk {chunk.chunk_id}")
            # Enhanced debugging: write to shared progress file if in scripts context
            if os.path.exists("debug_progress.txt"):
                with open("debug_progress.txt", "a") as logf:
                    logf.write(f"    [Graph] [{datetime.now().strftime('%H:%M:%S')}] Processing chunk {chunk.chunk_id}...\n")

            response = await self.llm.aask(prompt, schema=schema)
            final_data = self._parse_json_result(response)
            
            # 2. Gleaning Loop (Iterative Extraction)
            max_gleaning = getattr(self.config, 'max_gleaning', 0)
            
            if max_gleaning > 0:
                working_memory = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}
                ]
                
                for i in range(max_gleaning):
                    logger.info(f"Gleaning round {i+1} for chunk {chunk.chunk_id}")
                    working_memory.append({"role": "user", "content": GraphPrompt.CONTINUE_PROMPT})
                    
                    # Call LLM with the whole conversation context for better "memory"
                    # Note: We need a method in LLM that supports multi-turn or we manual concat
                    # Currently GeminiLLM.aask is a single prompt. Let's use it as a chat if supported.
                    # For now, let's manual concat or assume LLM supports list of messages.
                    
                    glean_response = await self.llm.aask(working_memory, schema=schema)
                    glean_data = self._parse_json_result(glean_response)
                    
                    # Merge results
                    if glean_data:
                        final_data["entities"].extend(glean_data.get("entities", []))
                        final_data["relations"].extend(glean_data.get("relations", []))
                        working_memory.append({"role": "assistant", "content": glean_response})
                        
                        # If no new data found, we can stop early
                        if not glean_data.get("entities") and not glean_data.get("relations"):
                            break
                    else:
                        break

            # 3. Process records to pipe-separated format for the builder
            records: List[str] = []
            
            for ent in final_data.get("entities", []):
                name = ent.get("name", "").strip()
                etype = ent.get("type", "").strip()
                desc = ent.get("description", "").strip()
                if name and etype:
                    records.append(f'"entity" | {name} | {etype} | {desc}')
            
            for rel in final_data.get("relations", []):
                src = rel.get("source", "").strip()
                tgt = rel.get("target", "").strip()
                rtype = rel.get("type", "").strip()
                desc = rel.get("description", "").strip()
                if src and tgt and rtype:
                    records.append(f'"relation" | {src} | {rtype} | {tgt} | {desc} | ')
            
            if os.path.exists("debug_progress.txt"):
                from datetime import datetime
                with open("debug_progress.txt", "a") as logf:
                    logf.write(f"    [Graph] [{datetime.now().strftime('%H:%M:%S')}] Completed chunk {chunk.chunk_id} with {len(records)} records.\n")
            
            return records
                    
        except Exception as e:
            logger.warning(f"Extraction failed for chunk {chunk.chunk_id}: {e}")
            return []

    def _parse_json_result(self, response: str) -> dict:
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            try:
                repaired_response = repair_json(response)
                return json.loads(repaired_response)
            except json.JSONDecodeError:
                # Regex fallback
                match = re.search(r'\{.*\}', response, re.DOTALL)
                if match:
                    try:
                        repaired_match = repair_json(match.group(0))
                        return json.loads(repaired_match)
                    except:
                        return {"entities": [], "relations": []}
                return {"entities": [], "relations": []}

    async def _build_graph_from_records(self, records: list[str], chunk_key: str):
        maybe_nodes, maybe_edges = defaultdict(list), defaultdict(list)

        for record in records:
            # Handle both JSON-parsed format (pipe separated) and legacy format
            if "|" in record:
                parts = [p.strip() for p in record.split("|")]
                label = parts[0].strip('"').lower()
                
                if label == "entity" and len(parts) >= 4:
                    entity = Entity(
                        entity_name=clean_str(parts[1]),
                        entity_type=clean_str(parts[2]),
                        description=clean_str(parts[3]),
                        source_id=chunk_key
                    )
                    maybe_nodes[entity.entity_name].append(entity)
                    
                elif label == "relation" and len(parts) >= 5:
                    rel = Relationship(
                        src_id=clean_str(parts[1]),
                        relation_name=clean_str(parts[2]),
                        tgt_id=clean_str(parts[3]),
                        description=clean_str(parts[4]),
                        source_id=chunk_key
                    )
                    maybe_edges[(rel.src_id, rel.tgt_id)].append(rel)
                    
        return dict(maybe_nodes), dict(maybe_edges)

    def get_graphml(self) -> str:
        return self._graph.get_graphml()
