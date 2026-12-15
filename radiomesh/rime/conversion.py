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
