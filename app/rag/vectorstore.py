"""DEPRECATED: This module is kept for backward compatibility.

Use app.rag.pageindex instead.
"""
import warnings
from app.rag.pageindex import build_page_index

warnings.warn(
    "vectorstore module is deprecated. Use app.rag.pageindex instead.",
    DeprecationWarning,
    stacklevel=2,
)


def build_hybrid_retriever(documents=None):
    """Legacy function - now wraps build_page_index."""
    return build_page_index(documents)


def build_vectorstore(documents):
    """Legacy function - now wraps build_page_index."""
    return build_page_index(documents)

