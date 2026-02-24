import sys
import logging
import networkx as nx
from collections import defaultdict
from types import ModuleType
from unittest.mock import MagicMock

# Setup Script Logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MrSE_Verify")

# 1. Mock Option.merged_config FIRST to prevent validation errors
mock_config_module = ModuleType("Option.merged_config")
mock_config_module.default_config = MagicMock()
mock_config_module.MergedConfig = MagicMock()
sys.modules["Option.merged_config"] = mock_config_module
sys.modules["src.framework.Option.merged_config"] = mock_config_module

# 2. Mock Core.Common.Logger
mock_core_logger_module = ModuleType("Core.Common.Logger")
mock_core_logger = MagicMock()
mock_core_logger_module.logger = mock_core_logger
sys.modules["Core.Common.Logger"] = mock_core_logger_module
sys.modules["src.framework.Core.Common.Logger"] = mock_core_logger_module

# 3. Mock src.core.common.logger (The alias used in MrSE)
mock_src_logger_module = ModuleType("src.core.common.logger")
mock_src_logger_module.logger = mock_core_logger
sys.modules["src.core.common.logger"] = mock_src_logger_module

# 4. Mock Core.Graph generic to block GraphFactory init
sys.modules["Core.Graph"] = MagicMock()
sys.modules["Core.Graph.GraphFactory"] = MagicMock()
sys.modules["Core.Graph.BaseGraph"] = MagicMock()

# 5. Mock src.core.graph.storage
sys.modules["src.core.graph.storage"] = MagicMock()

# 6. Mock src.core.retrieval.vector_store
sys.modules["src.core.retrieval.vector_store"] = MagicMock()
sys.modules["src.core.retrieval.vector_store"].SimpleVectorStore = MagicMock

# Adjust path to find the source files if necessary
sys.path.append("/home/jj/JJ2025/GraphRAG-Bench/src/framework")

# Now import the target classes
# We need to catch if src/__init__ tries to import stuff we haven't mocked
try:
    from src.core.e2m.mrse_partitioner import MrSEPartitioner
    from src.core.e2m.structural_hole_detector import StructuralHoleDetector
except ImportError as e:
    # Fallback: if src.__init__ is being naughty, might need to mock src itself?
    # But we need MrSEPartitioner code. A better way is to rely on the module system finding our mocks.
    # If src is a namespace package, it might be tricky.
    print(f"Import failed: {e}")
    # Try importing directly from file path if possible or assume success if we mocked enough.
    raise e

def run_verification():
    logger.info("Starting Verification...")
    
    # 1. Create Synthetic Multi-Relational Graph
    G = nx.Graph()
    
    # Community A: Nodes 1-5, strong 'friend' relation
    # Community B: Nodes 6-10, strong 'colleague' relation
    # Weak Bridge: 5-6 'acquaintance'
    
    # Add Nodes
    for i in range(1, 11):
        G.add_node(f"n{i}")
        
    # Add Intra-Community Edges
    # Comm A (Friend)
    edges_a = [(i, j) for i in range(1, 6) for j in range(i+1, 6)]
    for u, v in edges_a:
        G.add_edge(f"n{u}", f"n{v}", type="friend", weight=1.0)
        
    # Comm B (Colleague)
    edges_b = [(i, j) for i in range(6, 11) for j in range(i+1, 11)]
    for u, v in edges_b:
        G.add_edge(f"n{u}", f"n{v}", type="colleague", weight=1.0)
        
    # Bridge (Acquaintance)
    G.add_edge("n5", "n6", type="acquaintance", weight=0.5)
    
    logger.info(f"Graph Created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    
    # 2. Run MrSE Partitioner
    partitioner = MrSEPartitioner()
    partition = partitioner.fit(G)
    
    # 3. Verify Output Structure
    communities = partitioner.get_top_level_communities()
    logger.info(f"Top Level Communities: {communities}")
    
    if len(communities) > 1:
        logger.info("PASS: Stopping rule worked (Multiple communities returned).")
    else:
        logger.error("FAIL: Collapsed into single community!")
        
    # Check Height
    max_h = partitioner.get_max_height()
    logger.info(f"Max Tree Height: {max_h}")
    
    if max_h <= 1: # Height 1 means Leaf -> Root.
        logger.info("PASS: Tree is flattened (Height <= 1).")
    else:
        logger.error(f"FAIL: Tree height is {max_h} (Expected 1).")
        
    # 4. Verify Structural Hole Logic Compatibility
    # Mock Embeddings (Identity for simplicity or random)
    import numpy as np
    embeddings = {n: np.random.rand(10).tolist() for n in G.nodes()}
    
    detector = StructuralHoleDetector(G)
    # Detect holes between n5 and n6 (Bridge)
    # They should be in diff communities -> dist = 2 (RootA -> None, RootB -> None ? No LCA)
    
    # We need async run
    import asyncio
    async def run_det():
        return await detector.detect(
            mrse_tree=partitioner.tree_structure,
            node_heights=partitioner.node_heights,
            node_embeddings=embeddings,
            target_nodes=["n5", "n6"],
            sim_threshold=0.0 # Force check
        )
        
    holes = asyncio.run(run_det())
    logger.info(f"Holes Detected: {len(holes)}")
    
    if holes:
        h = holes[0]
        logger.info(f"Hole found: {h['node_a']['id']} - {h['node_b']['id']}")
        logger.info(f"Diagnosis: {h['diagnosis']}")
        
        dist = h['diagnosis']['tree_distance']
        if dist > 1:
             logger.info(f"PASS: Distance {dist} > 1 (Inter-community).")
        else:
             logger.error(f"FAIL: Distance {dist} too small.")
    else:
        logger.warning("No holes found. Might be due to random embeddings or threshold.")

if __name__ == "__main__":
    run_verification()
