import asyncio
import os
import networkx as nx
import json
from src.framework.Core.Graph.OptimizedGraphBuilder import OptimizedGraphBuilder
from src.framework.Core.Model.GeminiLLM import GeminiLLM
from src.framework.Core.Schema.ChunkSchema import TextChunk
from src.framework.src.core.common.logger import logger

async def debug_run():
    # 1. Setup minimal chunks
    chunks = [
        TextChunk(content="Apple Inc. is a technology company founded by Steve Jobs.", chunk_id="chunk_1"),
        TextChunk(content="Steve Jobs was the CEO of Apple. He also founded NeXT.", chunk_id="chunk_2"),
        TextChunk(content="NeXT was later acquired by Apple Inc. in 1997.", chunk_id="chunk_3")
    ]
    
    # 2. Setup Builder
    # We need a workspace and LLM
    class MockWorkspace:
        def __init__(self):
            self.working_dir = "./debug_output"
            os.makedirs(self.working_dir, exist_ok=True)
            
    class MockContext:
        def __init__(self):
            self.workspace = MockWorkspace()
            
    llm = GeminiLLM() # Ensure environment variables are set or mock if needed
    
    builder = OptimizedGraphBuilder()
    builder.llm = llm
    builder.context = MockContext()
    
    # 3. Execute Pipeline
    graph = await builder.execute(chunks, force_rebuild=True)
    
    # 4. Inspect Results
    # Check tree height
    max_h = 0
    for n, data in graph.nodes(data=True):
        max_h = max(max_h, data.get('mrse_height', 0))
    
    print(f"Max Tree Height: {max_h}")
    
    # Check reports
    repair_report_path = "./debug_output/repair_report.json"
    if os.path.exists(repair_report_path):
        with open(repair_report_path, 'r') as f:
            report = json.load(f)
            print(f"Found {len(report)} items in repair report.")
            if report:
                first = report[0]
                print(f"Node A Source IDs: {first['node_a'].get('source_ids')}")
                print(f"Node A Description: {first['node_a'].get('description')}")
                print(f"Repair Reason: {first.get('reason', 'N/A')}")
    else:
        print("Repair report not found.")

if __name__ == "__main__":
    asyncio.run(debug_run())
