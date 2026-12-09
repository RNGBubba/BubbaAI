"""UNBOUNDED machine memory: persistent, searchable, editable, consolidated."""

from .config import MemoryConfig

__all__ = ["GraphRAG", "MemoryConfig", "MemoryFabric", "open_memory"]


def __getattr__(name: str):
    if name in ("MemoryFabric", "open_memory"):
        from .api import MemoryFabric, open_memory

        return {"MemoryFabric": MemoryFabric, "open_memory": open_memory}[name]
    if name == "GraphRAG":
        from .graphrag import GraphRAG

        return GraphRAG
    raise AttributeError(name)
