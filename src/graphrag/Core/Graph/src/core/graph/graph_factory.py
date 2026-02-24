"""
Graph Builder Factory
"""
from src.core.graph.rkg_graph import RKGraph
from src.core.prompt.graph_prompt import GraphPrompt
from src.core.common.logger import logger
from src.core.common.utils import prase_json_from_response

class GraphBuilderFactory:
    def __init__(self, config, llm):
        self.config = config
        self.llm = llm
        self._ontology = None

    async def _discover_ontology(self, text: str):
        logger.info(f"[ontology] Discovering ontology...")
        prompt = GraphPrompt.ONTOLOGY_DISCOVERY.format(text=text)
        response = await self.llm.aask(prompt)
        
        try:
            parsed = prase_json_from_response(response)
            if isinstance(parsed, dict):
                self._ontology = {
                    "entity_types": parsed.get("entity_types", []),
                    "relation_types": parsed.get("relation_types", [])
                }
                if not self._ontology["entity_types"]:
                    raise ValueError("Discovered ontology is empty")
            else:
                raise ValueError("Parsed response is not a dict")
        except Exception as e:
            logger.error(f"[ontology] Failed to discover ontology: {e}")
            self._ontology = {
                "entity_types": ["entity", "concept", "person", "organization", "location", "event"],
                "relation_types": ["related_to", "associated_with", "part_of", "has_part"]
            }

    async def create_graph(self, chunks):
        # Discover ontology from first chunk if not set
        if chunks and not self._ontology:
            await self._discover_ontology(chunks[0].content)
            
        return RKGraph(self.config, self.llm, self._ontology)
