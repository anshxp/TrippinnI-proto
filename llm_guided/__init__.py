"""LLM-guided, file-scoped preprocessing planning.

Imports are lazy so `python -m llm_guided.providers` does not preload the
providers module through the package initializer.
"""

__all__ = ["LLMGuidedPipeline"]


def __getattr__(name):
    if name == "LLMGuidedPipeline":
        from .pipeline import LLMGuidedPipeline
        return LLMGuidedPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
