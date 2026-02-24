"""
Leiden Community Detection and Summarization
"""
import asyncio
import json
import networkx as nx
from collections import defaultdict
from typing import Dict, Any, List, Tuple
from graspologic.partition import hierarchical_leiden

from src.core.common.logger import logger
from src.core.common.utils import (
    clean_str, 
    list_to_quoted_csv_string, 
    truncate_list_by_token_size, 
    encode_string_by_tiktoken,
    repair_json
)
from src.core.common.schema import LeidenInfo, CommunityReport
from src.core.prompt.community_prompt import CommunityPrompt
from src.core.provider.base_llm import BaseLLM

class LeidenCommunity:
    def __init__(self, llm: BaseLLM):
        self.llm = llm
        self.community_schema: Dict[str, LeidenInfo] = {}
        
    async def detect_communities(self, graph: nx.Graph, max_cluster_size: int = 10, random_seed: int = 42):
        """
        Perform hierarchical Leiden community detection on the graph.
        """
        logger.info(f"Starting Leiden community detection. Graph size: {graph.number_of_nodes()} nodes.")
        if graph.number_of_nodes() == 0:
            logger.warning("Graph is empty, skipping community detection.")
            return

        # Ensure we work with the largest connected component if graph is not connected
        # Or process all components? The snippet used largest_cc.
        # Let's use the whole graph but graspologic might require connected components or handles it.
        # Graspologic's hierarchical_leiden works on the graph.
        
        try:
            community_mapping = hierarchical_leiden(
                graph,
                max_cluster_size=max_cluster_size,
                random_seed=random_seed,
            )
        except Exception as e:
            logger.error(f"Leiden detection failed: {e}")
            return

        node_communities = defaultdict(lambda: {"level": None, "cluster": None})
        
        # Parse results
        # hierarchical_leiden returns an object with node, cluster, level
        
        communities_by_level = defaultdict(lambda: defaultdict(list)) # level -> cluster_id -> nodes
        
        for partition in community_mapping:
            level = partition.level
            cluster = partition.cluster
            node = partition.node
            
            node_clean = clean_str(str(node))
            
            # We want to store the mapping
            # And also group by cluster to form LeidenInfo
            communities_by_level[level][cluster].append(node_clean)

        # Build schema
        self.community_schema = {}
        
        for level, clusters in communities_by_level.items():
            for cluster_id, nodes in clusters.items():
                
                # Identify edges within this cluster
                # This is an approximation or we iterate all edges in graph?
                # Efficient way: subgraph
                # Note: node names in 'nodes' must match graph nodes. 
                # Assuming graph nodes are strings.
                
                # Filter nodes that are actually in the graph (clean_str usage might mismatch if graph has raw strings)
                # But here we assume graph nodes are what we got back.
                
                cluster_key = f"{level}_{cluster_id}"
                
                # Get edges inside
                subgraph = graph.subgraph(nodes)
                edges = list(subgraph.edges())
                
                # Simple sub-community logic (not fully implemented from hierarchical structure here, 
                # but we can infer if needed. For now flat per level)
                
                info = LeidenInfo(
                    level=level,
                    cluster=cluster_id,
                    nodes=nodes,
                    edges=[(str(u), str(v)) for u, v in edges],
                    title=f"Community {cluster_id} (Level {level})"
                )
                self.community_schema[cluster_key] = info

        logger.info(f"Detected {len(self.community_schema)} communities across levels.")

    async def generate_reports(self, graph: nx.Graph, output_file: str = "community_reports.json"):
        """
        Generate reports for each community.
        """
        if not self.community_schema:
            logger.warning("No communities detected. Run detect_communities first.")
            return

        reports = []
        
        # Sort by level? The snippet processed all.
        sorted_communities = sorted(self.community_schema.items(), key=lambda x: x[1].level, reverse=True)
        
        tasks = []
        for key, info in sorted_communities:
             tasks.append(self._process_single_community(graph, key, info))
             
        # Run in chunks to avoid rate limits if necessary
        # For demo, gather all
        results = await asyncio.gather(*tasks)
        
        valid_reports = [r for r in results if r is not None]
        
        # Save to file
        with open(output_file, 'w') as f:
            json.dump([r.__dict__ for r in valid_reports], f, indent=2)
            
        logger.info(f"Saved {len(valid_reports)} community reports to {output_file}")
        
    async def _process_single_community(self, graph: nx.Graph, key: str, info: LeidenInfo) -> Any:
        try:
            context_str = await self._prepare_context(graph, info)
            
            prompt = CommunityPrompt.COMMUNITY_REPORT.format(input_text=context_str)
            
            # Using schema enforcement if possible, or just parse JSON
            response = await self.llm.aask(prompt)
            
            # Clean and Parse
            try:
                data = json.loads(response)
            except:
                try:
                    repaired = repair_json(response)
                    data = json.loads(repaired)
                except:
                     # Regex fallback
                    import re
                    match = re.search(r'\{.*\}', response, re.DOTALL)
                    if match:
                        try:
                            data = json.loads(match.group(0))
                        except:
                            logger.warning(f"Failed to parse report for community {key}")
                            return None
                    else:
                        return None

            report = CommunityReport(
                id=key,
                title=data.get("title", info.title),
                summary=data.get("summary", ""),
                rating=float(data.get("rating", 0.0)),
                rating_explanation=data.get("rating_explanation", ""),
                findings=data.get("findings", []),
                nodes=info.nodes,
                edges=info.edges
            )
            return report

        except Exception as e:
            logger.error(f"Error processing community {key}: {e}")
            return None

    async def _prepare_context(self, graph: nx.Graph, info: LeidenInfo, max_tokens: int = 4000) -> str:
        # Prepare node list
        node_rows = [["id", "entity", "type", "description"]]
        
        for node in info.nodes:
            if graph.has_node(node):
                data = graph.nodes[node]
                # Try to find description and type
                # Data structure depends on how it was saved in NetworkX
                # Usually we have 'description', 'entity_type' or similar
                desc = data.get("description", str(data))
                etype = data.get("entity_type", "entity")
                node_rows.append([node, node, etype, desc])
        
        # Prepare edge list
        edge_rows = [["source", "target", "description"]]
        for u, v in info.edges:
            if graph.has_edge(u, v):
                data = graph.get_edge_data(u, v)
                desc = data.get("description", "") # or weight
                edge_rows.append([u, v, desc])
                
        # Format
        nodes_csv = list_to_quoted_csv_string(node_rows)
        edges_csv = list_to_quoted_csv_string(edge_rows)
        
        # Simple truncation if needed (naive)
        # Ideally we truncate rows
        
        full_text = f"""
Entities:
```csv
{nodes_csv}
```
Relationships:
```csv
{edges_csv}
```
"""
        return full_text
