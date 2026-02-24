"""
Constants Module - System-wide constants and configuration
"""

import os
from pathlib import Path

# Graph Processing Constants
DEFAULT_ENTITY_TYPES = ["organization", "person", "geo", "event"]
DEFAULT_TUPLE_DELIMITER = "<|>"
DEFAULT_RECORD_DELIMITER = "##"
DEFAULT_COMPLETION_DELIMITER = "<|COMPLETE|>"

# Timeout Constants
USE_CONFIG_TIMEOUT = 0
LLM_API_TIMEOUT = 300

class PathManager:
    """Manages system paths and directories"""
    
    @staticmethod
    def get_package_root() -> Path:
        return Path.cwd()

    @staticmethod
    def get_project_root() -> Path:
        return PathManager.get_package_root()

# Global path constants
GRAPHRAG_ROOT = PathManager.get_project_root()
