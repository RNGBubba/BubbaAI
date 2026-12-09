"""Bubba AI: clean-room Ultra Hybrid decoder and UNBOUNDED machine memory.

This package deliberately does not import torch at import time. The model stack
imports it inside the modules that need it, so the persistent memory system
(``bubba.cognition.memory``) and the configuration helpers work on a machine
with no CUDA installation.
"""

__version__ = "0.1.0"
