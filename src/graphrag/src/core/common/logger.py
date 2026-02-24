"""
Logger Module - Logging configuration and utilities
"""

import sys
import os
from datetime import datetime
from typing import Optional, Callable, Any
from loguru import logger as _logger

class LogManager:
    """Manages logging configuration and setup"""
    
    def __init__(self):
        self._print_level = "INFO"
        self._llm_stream_log_func = self._default_llm_stream_log
        
    def configure_logging(
        self, 
        print_level: str = "INFO", 
        logfile_level: str = "DEBUG", 
        name: Optional[str] = None
    ) -> None:
        self._print_level = print_level
        
        current_date = datetime.now().strftime("%Y%m%d%H%M%S")
        
        if name:
            log_dir = os.path.join(name, "Logs")
        else:
            log_dir = "Logs"
            
        try:
            os.makedirs(log_dir, exist_ok=True)
            log_name = os.path.join(log_dir, f"{current_date}.log")
        except Exception:
            log_name = f"Logs/{current_date}.log"
            os.makedirs("Logs", exist_ok=True)

        _logger.remove()
        _logger.add(sys.stderr, level=print_level)
        _logger.add(log_name, level=logfile_level)
    
    def log_llm_stream(self, message: str) -> None:
        self._llm_stream_log_func(message)
    
    def set_llm_stream_log_function(self, func: Callable[[str], None]) -> None:
        self._llm_stream_log_func = func
    
    def _default_llm_stream_log(self, message: str) -> None:
        if self._print_level == "INFO":
            print(message, end="")

_log_manager = LogManager()

def define_log_level(
    print_level: str = "INFO", 
    logfile_level: str = "DEBUG", 
    name: Optional[str] = None
) -> Any:
    _log_manager.configure_logging(print_level, logfile_level, name)
    return _logger

def log_llm_stream(message: str) -> None:
    _log_manager.log_llm_stream(message)

# Initialize default logger
logger = define_log_level()
