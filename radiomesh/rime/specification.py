"""The RIME specification grammar and its compiler.

A specification such as ``"[Gp, (Kpq, Bpq), Gq]: [I, Q, U, V] -> [XX, XY, YX, YY]"``
names the terms of the measurement equation in chain order, followed by a header
that defines the polarisation conversion. Each term is a capital-letter symbol
followed by its locality: ``p`` (the left antenna), ``pq`` (the baseline) or ``q``
(the right antenna). A parenthesised group of terms, such as ``(Kpq, Bpq)`` or
``(Kpq)``, is allowed once.

:func:`compile_rime` parses a specification, checks it, and merges a term map
over a map of defaults into the binding of each symbol.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, get_args

from radiomesh.rime.conversion import STOKES_TO_CORR_CONV

Direction = Literal["forward", "adjoint"]
FeedType = Literal["linear", "circular"]
Locality = Literal["p", "pq", "q"]

DIRECTIONS: tuple[Direction, ...] = get_args(Direction)

RIME_EXEMPLAR = "[Gp, (Kpq, Bpq), Gq]: [I, Q, U, V] -> [XX, XY, YX, YY]"

STOKES = ("I", "Q", "U", "V")
LINEAR_CORRS = ("XX", "XY", "YX", "YY")
CIRCULAR_CORRS = ("RR", "RL", "LR", "LL")

# A parenthesised single name, such as (Kpq)
ONE_NAME_GROUP_REGEX = re.compile(r"\(\s*([A-Za-z_]\w*)\s*\)")

# A term such as Gp, Kpq or Gq: the symbol, then the locality
TERM_REGEX = re.compile(r"(?P<symbol>[A-Z])(?P<locality>pq|p|q)")


class RimeSpecificationError(ValueError):
  """Raised when a RIME specification is invalid."""


class RimeParseError(RimeSpecificationError):
  """Raised when a RIME specification doesn't follow the grammar."""


@dataclass(frozen=True)
class CompiledRime:
  """A compiled RIME specification.

  Attributes:
    bindings: The binding of each symbol in the specification, in chain order:
      the caller's term map merged over the kernel's defaults.
    p: The ``p`` symbols, in chain order.
    pq: The ``pq`` symbols, in chain order.
    q: The ``q`` symbols, in chain order.
    inputs: The header's left-hand side, in the order written.
    outputs: The header's right-hand side, in the order written.
    direction: Whether the header is written forward or adjoint.
    feed_type: ``"linear"`` or ``"circular"``.
  """

  bindings: Mapping[str, Any]
  p: tuple[str, ...]
  pq: tuple[str, ...]
  q: tuple[str, ...]
  inputs: tuple[str, ...]
  outputs: tuple[str, ...]
  direction: Direction
  feed_type: FeedType


def _parse_names(source: str, what: str) -> list[str | tuple[str, ...]]:
  """Parse ``source``, a bracketed list of names that may hold one level of
  parenthesised groups, such as ``[Gp, (Kpq, Bpq), Gq]``. A group of one name,
  such as ``(Kpq)``, needs no trailing comma."""
  # Python reads (Kpq) as the name Kpq, so make it the tuple (Kpq,)
  grouped = ONE_NAME_GROUP_REGEX.sub(r"(\1,)", source.strip())
  try:
    node = ast.parse(grouped, mode="eval").body
  except SyntaxError as e:
    raise RimeParseError(f"{what} '{source.strip()}' isn't a list: {e.msg}") from e

  if not isinstance(node, (ast.List, ast.Tuple)):
    raise RimeParseError(f"{what} '{source.strip()}' must be a bracketed list")

  result: list[str | tuple[str, ...]] = []

  for element in node.elts:
    if isinstance(element, ast.Name):
      result.append(element.id)
    elif isinstance(element, (ast.List, ast.Tuple)) and all(
      isinstance(e, ast.Name) for e in element.elts
    ):
      result.append(tuple(e.id for e in element.elts))  # type: ignore[attr-defined]
    else:
      raise RimeParseError(
        f"{what} '{source.strip()}' holds '{ast.unparse(element)}', "
        f"which is neither a name nor a group of names"
      )

  return result


def _parse_header_side(source: str) -> tuple[str, ...]:
  names = _parse_names(source, "Polarisation header side")
  if not all(isinstance(n, str) for n in names):
    raise RimeParseError(
      f"Polarisation header side '{source.strip()}' can't hold a group"
    )
  return tuple(n.upper() for n in names)  # type: ignore[union-attr]


def parse_rime(
  rime: str,
) -> tuple[tuple[tuple[str, Locality], ...], tuple[str, ...], tuple[str, ...]]:
  """Parse a RIME specification into its terms, in chain order, as
  ``(symbol, locality)`` pairs, and the two sides of its header."""
  if len(parts := rime.split(":")) != 2:
    raise RimeParseError(f"RIME '{rime}' is not of the form '{RIME_EXEMPLAR}'")

  chain_source, header_source = parts

  if len(sides := header_source.split("->")) != 2:
    raise RimeParseError(
      f"RIME header '{header_source.strip()}' is not of the form "
      f"'[I, Q, U, V] -> [XX, XY, YX, YY]'"
    )

  inputs = _parse_header_side(sides[0])
  outputs = _parse_header_side(sides[1])

  terms: list[tuple[str, Locality]] = []
  groups = 0

  for element in _parse_names(chain_source, "RIME chain"):
    if isinstance(element, tuple):
      if (groups := groups + 1) > 1:
        raise RimeParseError(
          f"RIME chain '{chain_source.strip()}' has more than one group of terms"
        )
      terms.extend(_parse_term(t) for t in element)
    else:
      terms.append(_parse_term(element))

  return tuple(terms), inputs, outputs


def _parse_term(term: str) -> tuple[str, Locality]:
  if (m := TERM_REGEX.fullmatch(term)) is None:
    raise RimeParseError(
      f"Term '{term}' is not of the form Gp, Gpq or Gq, where G is the term's "
      f"symbol and p, pq or q its locality: the left antenna, the baseline "
      f"or the right antenna"
    )
  return m.group("symbol"), m.group("locality")  # type: ignore[return-value]


def compile_rime(
  rime: str,
  terms: Mapping[str, Any],
  defaults: Mapping[str, Any],
  direction: Direction,
) -> CompiledRime:
  """Compile a RIME specification and a term map into bindings.

  Args:
    rime: The specification, such as
      ``"[Gp, (Kpq, Bpq), Gq]: [I, Q, U, V] -> [XX, XY, YX, YY]"``.
    terms: The caller's map from symbols to bindings.
    defaults: The kernel's default map, which ``terms`` is merged over.
    direction: The direction of the kernel's operator: ``"forward"`` headers
      have correlations on the right, ``"adjoint"`` ones on the left.

  Returns:
    The compiled specification.

  Raises:
    RimeSpecificationError: If the specification is invalid, naming the
      symbol or product concerned.
  """
  if direction not in DIRECTIONS:
    raise RimeSpecificationError(
      f"Direction {direction!r} is neither {_quoted(DIRECTIONS)}"
    )

  chain, inputs, outputs = parse_rime(rime)
  _check_chain(chain)
  feed_type = _check_header(inputs, outputs, direction)
  merged = {**defaults, **terms}

  if unbound := [s for s in dict.fromkeys(s for s, _ in chain) if s not in merged]:
    raise RimeSpecificationError(
      f"Symbols {_quoted(unbound)} in '{rime}' aren't bound "
      "by the term map or the defaults"
    )

  def symbols(locality: Locality) -> tuple[str, ...]:
    return tuple(s for s, lo in chain if lo == locality)

  return CompiledRime(
    bindings={s: merged[s] for s, _ in chain},
    p=symbols("p"),
    pq=symbols("pq"),
    q=symbols("q"),
    inputs=inputs,
    outputs=outputs,
    direction=direction,
    feed_type=feed_type,
  )


LOCALITY_ORDER: Mapping[Locality, int] = {"p": 0, "pq": 1, "q": 2}


def _check_chain(chain: tuple[tuple[str, Locality], ...]) -> None:
  """Check that the terms are ordered p, pq, q"""
  for (s0, lo0), (s1, lo1) in zip(chain, chain[1:]):
    if LOCALITY_ORDER[lo1] < LOCALITY_ORDER[lo0]:
      raise RimeSpecificationError(
        f"Term '{s1}{lo1}' follows '{s0}{lo0}', but terms must be ordered p, pq, q"
      )

  p = [s for s, lo in chain if lo == "p"]
  q = [s for s, lo in chain if lo == "q"][::-1]

  for i in range(max(len(p), len(q))):
    if i >= len(q):
      raise RimeSpecificationError(f"'{p[i]}p' has no q term to mirror it")
    if i >= len(p):
      raise RimeSpecificationError(f"'{q[i]}q' has no p term to mirror it")
    if p[i] != q[i]:
      raise RimeSpecificationError(
        f"'{p[i]}p' must mirror '{p[i]}q', but '{q[i]}q' stands in its place"
      )


def _quoted(names: Iterable[str]) -> str:
  return ", ".join(repr(n) for n in names)


def _side_kind(side: tuple[str, ...], header: str) -> Literal["stokes", "corrs"]:
  """Whether a header side holds Stokes parameters or correlations"""
  if not side:
    raise RimeSpecificationError(f"Header '{header}' has an empty side")
  if unknown := [n for n in side if n not in STOKES and n not in STOKES_TO_CORR_CONV]:
    raise RimeSpecificationError(
      f"Header '{header}' has {_quoted(unknown)}, which are neither "
      f"Stokes parameters {_quoted(STOKES)} nor correlations "
      f"{_quoted(LINEAR_CORRS + CIRCULAR_CORRS)}"
    )
  if repeated := [n for n in dict.fromkeys(side) if side.count(n) > 1]:
    raise RimeSpecificationError(f"Header '{header}' repeats {_quoted(repeated)}")
  if all(n in STOKES for n in side):
    return "stokes"
  if any(n in STOKES for n in side):
    raise RimeSpecificationError(
      f"Header '{header}' mixes Stokes parameters and correlations "
      f"in [{', '.join(side)}]"
    )
  return "corrs"


def _check_header(
  inputs: tuple[str, ...], outputs: tuple[str, ...], direction: Direction
) -> FeedType:
  """Check the header against ``direction`` and return its feed type"""
  header = f"[{', '.join(inputs)}] -> [{', '.join(outputs)}]"
  kinds = (_side_kind(inputs, header), _side_kind(outputs, header))

  if kinds == ("stokes", "stokes"):
    raise RimeSpecificationError(f"Header '{header}' has no correlations")

  if kinds == ("corrs", "stokes") and direction == "forward":
    raise RimeSpecificationError(
      f"Header '{header}' is written adjoint, with correlations on the left, "
      f"but the direction is forward"
    )

  if kinds == ("stokes", "corrs") and direction == "adjoint":
    raise RimeSpecificationError(
      f"Header '{header}' is written forward, with correlations on the right, "
      f"but the direction is adjoint"
    )

  if kinds[0] == "corrs":
    raise RimeSpecificationError(
      f"Header '{header}' has correlations on the left, producing "
      f"{_quoted(outputs)}, but only Stokes to correlations headers "
      f"are supported"
    )

  if set(outputs) <= set(LINEAR_CORRS):
    feed_type: FeedType = "linear"
  elif set(outputs) <= set(CIRCULAR_CORRS):
    feed_type = "circular"
  else:
    _raise_mixed_feeds(header, outputs)

  # Missing Stokes values are never filled with zeros here
  for output in outputs:
    pairs = STOKES_TO_CORR_CONV[output]
    if not any(set(pair) <= set(inputs) for pair in pairs):
      raise RimeSpecificationError(
        f"Header '{header}' can't build {output!r} from its inputs: "
        f"it needs one of the input pairs {_quoted(map(str, pairs))}"
      )

  return feed_type


def _raise_mixed_feeds(header: str, outputs: tuple[str, ...]) -> NoReturn:
  linear = [c for c in outputs if c in LINEAR_CORRS]
  circular = [c for c in outputs if c in CIRCULAR_CORRS]
  raise RimeSpecificationError(
    f"Header '{header}' mixes linear correlations {_quoted(linear)} and circular "
    f"correlations {_quoted(circular)}: they must be purely linear or "
    f"purely circular"
  )
