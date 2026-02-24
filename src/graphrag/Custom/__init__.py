"""Custom plugin package for optional components and registrations.

Place small registration helpers here so `main.py` can import
and register optional components at startup without crashing when
the directory is missing.
"""

__all__ = ["register_optimized_components"]
