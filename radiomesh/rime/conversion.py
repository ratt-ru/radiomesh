"""Polarisation conversion tables.

From codex-africanus's ``africanus/model/coherency/conversion.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

# For each correlation, the pair of Stokes parameters that produce it,
# and the function producing it from them.
STOKES_TO_CORR_CONV: Mapping[
  str, Mapping[tuple[str, str], Callable[[Any, Any], Any]]
] = {
  "RR": {("I", "V"): lambda i, v: i + v + 0j},
  "RL": {("Q", "U"): lambda q, u: q + u * 1j},
  "LR": {("Q", "U"): lambda q, u: q - u * 1j},
  "LL": {("I", "V"): lambda i, v: i - v + 0j},
  "XX": {("I", "Q"): lambda i, q: i + q + 0j},
  "XY": {("U", "V"): lambda u, v: u + v * 1j},
  "YX": {("U", "V"): lambda u, v: u - v * 1j},
  "YY": {("I", "Q"): lambda i, q: i - q + 0j},
}

# For each Stokes parameter, the pairs of correlations that produce it,
# and the function producing it from them: the inverse of STOKES_TO_CORR_CONV.
CORR_TO_STOKES_CONV: Mapping[
  str, Mapping[tuple[str, str], Callable[[Any, Any], Any]]
] = {
  "I": {
    ("XX", "YY"): lambda xx, yy: (xx + yy) / 2,
    ("RR", "LL"): lambda rr, ll: (rr + ll) / 2,
  },
  "Q": {
    ("XX", "YY"): lambda xx, yy: (xx - yy) / 2,
    ("RL", "LR"): lambda rl, lr: (rl + lr) / 2,
  },
  "U": {
    ("XY", "YX"): lambda xy, yx: (xy + yx) / 2,
    ("RL", "LR"): lambda rl, lr: (rl - lr) / 2j,
  },
  "V": {
    ("XY", "YX"): lambda xy, yx: (xy - yx) / 2j,
    ("RR", "LL"): lambda rr, ll: (rr - ll) / 2,
  },
}

# The adjoint of STOKES_TO_CORR_CONV: CORR_TO_STOKES_CONV without the 1/2,
# as Tᴴ = 2 T⁻¹. The gridder applies it, leaving the 1/2 to the caller.
CORR_TO_STOKES_ADJOINT_CONV: Mapping[
  str, Mapping[tuple[str, str], Callable[[Any, Any], Any]]
] = {
  "I": {
    ("XX", "YY"): lambda xx, yy: xx + yy,
    ("RR", "LL"): lambda rr, ll: rr + ll,
  },
  "Q": {
    ("XX", "YY"): lambda xx, yy: xx - yy,
    ("RL", "LR"): lambda rl, lr: rl + lr,
  },
  "U": {
    ("XY", "YX"): lambda xy, yx: xy + yx,
    ("RL", "LR"): lambda rl, lr: (rl - lr) / 1j,
  },
  "V": {
    ("XY", "YX"): lambda xy, yx: (xy - yx) / 1j,
    ("RR", "LL"): lambda rr, ll: rr - ll,
  },
}
