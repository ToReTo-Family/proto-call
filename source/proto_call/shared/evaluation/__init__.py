"""Метрики качества аудиопайплайнов ProtoCall."""
__all__ = ["evaluate"]


def __getattr__(name):
    if name == "evaluate":
        from .report import evaluate
        return evaluate
    raise AttributeError(name)
