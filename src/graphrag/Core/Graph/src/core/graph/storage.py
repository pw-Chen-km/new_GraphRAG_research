"""
NetworkX-based graph storage implementation.
"""
import networkx as nx
from typing import Any, Dict, List, Optional, Tuple

class NetworkXStorage:
    def __init__(self):
        self.graph = nx.Graph()
        # Reverse index: chunk_id -> list of entity_names
        self.chunk_to_entities: Dict[str, List[str]] = {}

    async def has_node(self, node_id: str) -> bool:
        return self.graph.has_node(node_id)
        
    async def get_node_count(self) -> int:
        return self.graph.number_of_nodes()
    
    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        return self.graph.has_edge(source_node_id, target_node_id)
    
    async def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self.graph.nodes.get(node_id)
    
    async def get_edge(self, source_node_id: str, target_node_id: str) -> Optional[Dict[str, Any]]:
        return self.graph.edges.get((source_node_id, target_node_id))
    
    async def upsert_node(self, node_id: str, node_data: Dict[str, Any]) -> bool:
        self.graph.add_node(node_id, **node_data)
        
        # Update reverse index
        source_ids = node_data.get("source_ids", [])
        if "source_id" in node_data:
            source_ids.append(node_data["source_id"])
            
        for src_id in source_ids:
            if src_id not in self.chunk_to_entities:
                self.chunk_to_entities[src_id] = []
            if node_id not in self.chunk_to_entities[src_id]:
                self.chunk_to_entities[src_id].append(node_id)
                
        return True
    
    async def upsert_edge(self, source_node_id: str, target_node_id: str, edge_data: Dict[str, Any]) -> bool:
        self.graph.add_edge(source_node_id, target_node_id, **edge_data)
        return True

    def get_entities_by_chunk(self, chunk_id: str) -> List[str]:
        return self.chunk_to_entities.get(chunk_id, [])

    def get_graphml(self) -> str:
        import json
        # Create a copy to avoid modifying the original graph
        G = self.graph.copy()
        
        # 1. Scrub Nodes: Ensure all attributes are primitive or JSON strings
        for node, data in G.nodes(data=True):
            for k, v in list(data.items()):
                if isinstance(v, (list, dict, set)):
                    if isinstance(v, set):
                        v = list(v)
                    try:
                        data[k] = json.dumps(v)
                    except:
                        data[k] = str(v)
        
        # 2. Scrub Edges
        for u, v, data in G.edges(data=True):
            for k, val in list(data.items()):
                if isinstance(val, (list, dict, set)):
                    if isinstance(val, set):
                        val = list(val)
                    try:
                        data[k] = json.dumps(val)
                    except:
                        data[k] = str(val)

        # 3. Aggressive Graph-Level Scrubbing
        # NetworkX's GraphML writer is extremely sensitive to certain keys in G.graph.
        # We only keep keys we explicitly use, and ensure they are serialized.
        allowed_graph_keys = {'chunks_json', 'node_count', 'edge_count', 'created_at'}
        new_graph_attrs = {}
        for k, v in list(G.graph.items()):
            if k in allowed_graph_keys:
                if isinstance(v, (list, dict)):
                    try:
                        new_graph_attrs[k] = json.dumps(v)
                    except:
                        new_graph_attrs[k] = str(v)
                else:
                    new_graph_attrs[k] = v
        # Completely replace G.graph to remove any latent "strings that should be dicts" (like 'default')
        G.graph = new_graph_attrs
                    
        return "\n".join(nx.generate_graphml(G))

    def load_graphml(self, xml_string: str):
        import io
        import json
        import ast
        
        # Load the graph using NetworkX
        fileobj = io.BytesIO(xml_string.encode('utf-8'))
        try:
            self.graph = nx.read_graphml(fileobj)
        except Exception as e:
            logger.error(f"NetworkX failed to read GraphML: {e}")
            self.graph = nx.Graph()
            return
            
        # Rebuild the chunk_to_entities index and deserialize complex attributes
        self.chunk_to_entities = {}
        
        # Process Nodes
        for node_id in list(self.graph.nodes()):
            node_data = self.graph.nodes[node_id]
            for k, v in list(node_data.items()):
                if isinstance(v, str):
                    # Try to deserialize JSON or literals (lists/dicts)
                    if (v.startswith('[') and v.endswith(']')) or (v.startswith('{') and v.endswith('}')):
                        try:
                            # Try JSON first
                            node_data[k] = json.loads(v)
                        except:
                            try:
                                # Fallback to literal eval for older formats
                                node_data[k] = ast.literal_eval(v)
                            except:
                                pass # Keep as string
            
            # Ensure source_ids is always a list
            source_ids = node_data.get("source_ids", [])
            if not isinstance(source_ids, list):
                source_ids = [source_ids] if source_ids else []
            node_data["source_ids"] = source_ids
            
            # Update the reverse index
            for src_id in source_ids:
                if not src_id: continue
                if src_id not in self.chunk_to_entities:
                    self.chunk_to_entities[src_id] = []
                if node_id not in self.chunk_to_entities[src_id]:
                    self.chunk_to_entities[src_id].append(node_id)

        # Deserialze Graph attributes
        for k, v in list(self.graph.graph.items()):
            if isinstance(v, str):
                if (v.startswith('[') and v.endswith(']')) or (v.startswith('{') and v.endswith('}')):
                    try:
                        self.graph.graph[k] = json.loads(v)
                    except:
                        try:
                            self.graph.graph[k] = ast.literal_eval(v)
                        except:
                            pass
