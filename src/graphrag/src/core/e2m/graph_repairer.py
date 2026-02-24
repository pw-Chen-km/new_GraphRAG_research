"""
Graph Repairer.
Executes Step 3 of the Entropy-Guided Topological Diagnosis:
Targeted Evidence-Backed Graph Repair.
"""

import asyncio
from typing import List, Dict, Any, Optional
from src.core.common.logger import logger
from src.core.prompt.graph_prompt import GraphPrompt
from src.core.common.utils import prase_json_from_response

class GraphRepairer:
    def __init__(self, llm: Any, graph_storage: Any, chunks: Dict[str, str]):
        """
        Args:
            llm: LLM client (e.g. GeminiLLM)
            graph_storage: Storage interface (NetworkXStorage)
            chunks: Dictionary of chunk_id -> content
        """
        self.llm = llm
        self.graph_storage = graph_storage
        self.chunks = chunks

    async def repair(self, holes: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Takes diagnosed holes and attempts to verify connections via LLM.
        
        Args:
            holes: Ranked list of structural holes.
            top_k: Number of most significant holes to process.
        """
        to_process = holes[:top_k]
        logger.info(f"Starting repair for top {len(to_process)} structural holes...")
        
        results = []
        # Parallelize with semaphore
        sem = asyncio.Semaphore(5)
        
        async def process_one(hole):
            async with sem:
                return await self._verify_and_repair(hole)
        
        tasks = [process_one(h) for h in to_process]
        results = await asyncio.gather(*tasks)
        
        # Filter successful repairs
        repaired_count = sum(1 for r in results if r.get("repaired"))
        logger.info(f"Repair complete. {repaired_count} new relations established.")
        
        return results

    async def _verify_and_repair(self, hole: Dict[str, Any]) -> Dict[str, Any]:
        node_a = hole["node_a"]
        node_b = hole["node_b"]
        
        # 1. Gather Context
        # Combine source chunks from both nodes
        source_ids = list(set(node_a.get("source_ids", []) + node_b.get("source_ids", [])))
        context_parts = []
        for sid in source_ids:
            if sid in self.chunks:
                context_parts.append(self.chunks[sid])
        
        context_text = "\n---\n".join(context_parts)
        if not context_text:
            context_text = "No original text context available."

        # 2. Invoke LLM
        prompt = GraphPrompt.REPAIR_RELATION_V1.format(
            node_a_name=node_a["name"],
            node_a_type=node_a["type"],
            node_a_desc=node_a["description"],
            node_b_name=node_b["name"],
            node_b_type=node_b["type"],
            node_b_desc=node_b["description"],
            context=context_text
        )
        
        try:
            response = await self.llm.aask(prompt)
            data = prase_json_from_response(response)
            
            if data.get("exists"):
                rel_info = data["relation"]
                # 3. Add to Graph
                new_edge = {
                    "src_id": node_a["id"],
                    "tgt_id": node_b["id"],
                    "relation_name": rel_info["type"],
                    "description": rel_info["description"],
                    "confidence": rel_info.get("confidence", 5),
                    "source_ids": ["structural_hole_repair"]
                }
                if hasattr(self.graph_storage, 'upsert_edge'):
                    await self.graph_storage.upsert_edge(node_a["id"], node_b["id"], new_edge)
                else:
                    # Standard NetworkX graph
                    self.graph_storage.add_edge(node_a["id"], node_b["id"], **new_edge)
                
                logger.info(f"✅ Repaired Edge: {node_a['id']} --[{rel_info['type']}]--> {node_b['id']} (Confidence: {rel_info.get('confidence', 5)})")
                
                return {
                    "hole": hole,
                    "repaired": True,
                    "relation": new_edge
                }
            else:
                return {
                    "hole": hole,
                    "repaired": False,
                    "reason": "LLM found no evidence of relationship in context."
                }
                
        except Exception as e:
            logger.error(f"Failed to repair hole {node_a['name']} - {node_b['name']}: {e}")
            return {
                "hole": hole,
                "repaired": False,
                "reason": f"Error: {str(e)}"
            }
