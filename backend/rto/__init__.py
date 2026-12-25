"""Isolated COD RTO prediction subsystem for RETRA.

The subsystem is disabled by default. No approved RTO model exists yet, so
``POST /predict/rto`` returns 503 and never uses the product-return model.
"""

from .config import CONTRACT_VERSION, SCORE_SEMANTICS

__all__ = ["CONTRACT_VERSION", "SCORE_SEMANTICS"]
