"""Registration helper for the OptimizedGraphBuilder plugin.

This module exposes `register_optimized_components()` which is imported
and called by `main.py` if the `Custom` package exists. The function
registers `OptimizedGraphBuilder` with the `GraphBuilderFactory` so the
factory can instantiate it when the config requests `optimized_graph`.
"""
from typing import Callable

def register_optimized_components():
    try:
        from Core.Graph.OptimizedGraphBuilder import OptimizedGraphBuilder
        from Core.Graph.GraphBuilderFactory import GraphBuilderFactory, GraphType
        from Core.Common.Logger import logger

        GraphBuilderFactory.register_builder(GraphType.OPTIMIZED, OptimizedGraphBuilder)
        logger.info("Custom.register_optimized: OptimizedGraphBuilder registered successfully")
    except Exception as e:
        # Fail gracefully: main.py imports this in a try/except block
        try:
            from Core.Common.Logger import logger
            logger.exception(f"Custom.register_optimized: Failed to register optimized builder: {e}")
        except Exception:
            # If logger isn't available, fallback to print
            print(f"Failed to register optimized builder: {e}")
