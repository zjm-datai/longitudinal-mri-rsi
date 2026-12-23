"""Independent longitudinal MRI research components.

This package is intentionally separate from the frozen Qwen baseline code.
Keep imports lazy so pure NumPy preprocessing can run without PyTorch.
"""

__all__ = ["LongitudinalCompressor"]


def __getattr__(name):
    if name == "LongitudinalCompressor":
        from .temporal import LongitudinalCompressor
        return LongitudinalCompressor
    raise AttributeError(name)
