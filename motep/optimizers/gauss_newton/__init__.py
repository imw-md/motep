"""Gauss-Newton solvers and the optimizers that fit MTPs with them.

``lm``, ``varpro`` and ``problem`` do not depend on the rest of motep.
"""

from motep.optimizers.gauss_newton.lm import GaussNewtonLM, LMOptions

__all__ = [
    "GaussNewtonLM",
    "LMOptions",
]
