"""The RIME specification grammar and its compiler.

A specification such as ``"[Gp, (Kpq, Bpq), Gq]: [I, Q, U, V] -> [XX, XY, YX, YY]"``
names the terms of the measurement equation in chain order, followed by a header
that defines the polarisation conversion. A header converts Stokes parameters to
correlations (``[I, Q, U, V] -> [XX, XY, YX, YY]``, written forward), correlations
to Stokes parameters (``[XX, XY, YX, YY] -> [I, Q, U, V]``, written adjoint), or
selects correlations (``[XX, XY, YX, YY] -> [XX, XY, YX, YY]``, either
direction).

Each term is a capital-letter symbol followed by its locality: ``p`` (the left
antenna), ``pq`` (the baseline) or ``q`` (the right antenna).

The parentheses hold the group: the terms inside the sum over sources. Terms
outside the group must be direction-independent, and a specification with no
group has no sum over sources, so ``[Gp, Kpq, Gq]`` says that all three terms are
direction-independent. There is at most one group, written ``(Kpq, Bpq)`` or
``(Kpq)``. At the outer level the group stands in a ``pq`` term's place, so the
outer terms are ordered ``p``, then ``pq`` terms and the group, then ``q``. Inside
the group, terms are ordered ``p``, ``pq``, ``q``. On each level, the ``p`` terms
mirror the ``q`` terms.

:func:`compile_rime` parses a specification, checks it, and merges a term map
over a map of defaults into the binding of each symbol.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, get_args

from radiomesh.rime.conversion import CORR_TO_STOKES_CONV, STOKES_TO_CORR_CONV

Direction = Literal["forward", "adjoint"]
FeedType = Literal["linear", "circular"]
Locality = Literal["p", "pq", "q"]

DIRECTIONS: tuple[Direction, ...] = get_args(Direction)

RIME_EXEMPLAR = "[Gp, (Kpq, Bpq), Gq]: [I, Q, U, V] -> [XX, XY, YX, YY]"

STOKES = ("I", "Q", "U", "V")
LINEAR_CORRS = ("XX", "XY", "YX", "YY")
CIRCULAR_CORRS = ("RR", "RL", "LR", "LL")
FEED_CORRS: Mapping[FeedType, tuple[str, ...]] = {
  "linear": LINEAR_CORRS,
  "circular": CIRCULAR_CORRS,
}

# A parenthesised single name, such as (Kpq)
ONE_NAME_GROUP_REGEX = re.compile(r"\(\s*([A-Za-z_]\w*)\s*\)")

# A term such as Gp, Kpq or Gq: the symbol, then the locality
TERM_REGEX = re.compile(r"(?P<symbol>[A-Z])(?P<locality>pq|p|q)")


@dataclass(frozen=True)
class Term:
  """A term of a RIME specification, such as ``Gp``."""

  symbol: str
  locality: Locality

  def __str__(self) -> str:
    return f"{self.symbol}{self.locality}"


Group = tuple[Term, ...]
Chain = tuple["Term | Group", ...]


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
    chain: The terms as written, with the group, if any, as a nested tuple in
      its place: ``[Gp, (Kpq, Bpq), Gq]`` gives ``(Gp, (Kpq, Bpq), Gq)``.
    inputs: The header's left-hand side, in the order written.
    outputs: The header's right-hand side, in the order written.
    direction: Whether the header is written forward or adjoint.
    feed_type: ``"linear"`` or ``"circular"``.
  """

  bindings: Mapping[str, Any]
  chain: Chain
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


def parse_rime(rime: str) -> tuple[Chain, tuple[str, ...], tuple[str, ...]]:
  """Parse a RIME specification into its chain and the two sides of its header."""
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

  chain: list[Term | Group] = []
  groups = 0

  for element in _parse_names(chain_source, "RIME chain"):
    if isinstance(element, tuple):
      if (groups := groups + 1) > 1:
        raise RimeParseError(
          f"RIME chain '{chain_source.strip()}' has more than one group of terms"
        )
      if not element:
        raise RimeParseError(f"RIME chain '{chain_source.strip()}' has an empty group")
      chain.append(tuple(_parse_term(t) for t in element))
    else:
      chain.append(_parse_term(element))

  return tuple(chain), inputs, outputs


def _parse_term(term: str) -> Term:
  if (m := TERM_REGEX.fullmatch(term)) is None:
    raise RimeParseError(
      f"Term '{term}' is not of the form Gp, Gpq or Gq, where G is the term's "
      f"symbol and p, pq or q its locality: the left antenna, the baseline "
      f"or the right antenna"
    )
  return Term(m.group("symbol"), m.group("locality"))  # type: ignore[arg-type]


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
      have correlations on the right, ``"adjoint"`` ones on the left. A
      correlations to correlations header can't show its direction, so it is
      taken from here.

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

  symbols = dict.fromkeys(t.symbol for t in _terms(chain))

  if unbound := [s for s in symbols if s not in merged]:
    raise RimeSpecificationError(
      f"Symbols {_quoted(unbound)} in '{rime}' aren't bound "
      "by the term map or the defaults"
    )

  return CompiledRime(
    bindings={s: merged[s] for s in symbols},
    chain=chain,
    inputs=inputs,
    outputs=outputs,
    direction=direction,
    feed_type=feed_type,
  )


def _terms(chain: Chain) -> list[Term]:
  """The chain's terms in order, with the group's spliced in"""
  return [t for e in chain for t in (e if isinstance(e, tuple) else (e,))]


LOCALITY_ORDER: Mapping[Locality, int] = {"p": 0, "pq": 1, "q": 2}


def _check_chain(chain: Chain) -> None:
  """Check the order and the mirroring of the outer level and of the group.
  At the outer level, the group stands in a pq term's place."""

  def rank(e: Term | Group) -> int:
    return LOCALITY_ORDER["pq" if isinstance(e, tuple) else e.locality]

  def name(e: Term | Group) -> str:
    return "the group" if isinstance(e, tuple) else f"'{e}'"

  for e0, e1 in zip(chain, chain[1:]):
    if rank(e1) < rank(e0):
      raise RimeSpecificationError(
        f"Term {name(e1)} follows {name(e0)}, but terms outside the group must "
        f"be ordered p, then pq terms and the group, then q"
      )

  groups = [e for e in chain if isinstance(e, tuple)]

  for group in groups:
    for t0, t1 in zip(group, group[1:]):
      if LOCALITY_ORDER[t1.locality] < LOCALITY_ORDER[t0.locality]:
        raise RimeSpecificationError(
          f"Term '{t1}' follows '{t0}', but terms in the group must be "
          f"ordered p, pq, q"
        )

  _check_mirror([e for e in chain if isinstance(e, Term)], "outside the group")

  for group in groups:
    _check_mirror(list(group), "in the group")


def _check_mirror(terms: list[Term], where: str) -> None:
  p = [t.symbol for t in terms if t.locality == "p"]
  q = [t.symbol for t in terms if t.locality == "q"][::-1]

  for i in range(max(len(p), len(q))):
    if i >= len(q):
      raise RimeSpecificationError(f"'{p[i]}p' has no q term {where} to mirror it")
    if i >= len(p):
      raise RimeSpecificationError(f"'{q[i]}q' has no p term {where} to mirror it")
    if p[i] != q[i]:
      raise RimeSpecificationError(
        f"'{p[i]}p' must mirror '{p[i]}q' {where}, but '{q[i]}q' stands in its "
        f"place"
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

  corrs = [c for c in inputs + outputs if c not in STOKES]

  feed_types = [f for f, fc in FEED_CORRS.items() if set(corrs) <= set(fc)]

  if not feed_types:
    _raise_mixed_feeds(header, corrs)

  feed_type = feed_types[0]

  if kinds == ("corrs", "corrs"):
    # The header can't show its direction, so the caller's is trusted
    if missing := [c for c in outputs if c not in inputs]:
      raise RimeSpecificationError(
        f"Header '{header}' can't produce {_quoted(missing)}: each output of "
        f"a correlations to correlations header must be among its inputs"
      )
  elif kinds == ("stokes", "corrs"):
    _check_buildable(header, inputs, outputs, STOKES_TO_CORR_CONV, STOKES)
  else:
    _check_buildable(
      header, inputs, outputs, CORR_TO_STOKES_CONV, FEED_CORRS[feed_type]
    )

  return feed_type


def _check_buildable(
  header: str,
  inputs: tuple[str, ...],
  outputs: tuple[str, ...],
  table: Mapping[str, Mapping[tuple[str, str], Any]],
  pair_names: tuple[str, ...],
) -> None:
  """Check that ``table`` builds every output from a pair of the inputs,
  considering only its pairs drawn from ``pair_names``, such as one feed's
  correlations. Missing values are never filled with zeros here."""
  for output in outputs:
    pairs = [p for p in table[output] if set(p) <= set(pair_names)]
    if not any(set(pair) <= set(inputs) for pair in pairs):
      raise RimeSpecificationError(
        f"Header '{header}' can't build {output!r} from its inputs: "
        f"it needs the input pair {_quoted(map(str, pairs))}"
      )


def _raise_mixed_feeds(header: str, corrs: list[str]) -> NoReturn:
  corrs = list(dict.fromkeys(corrs))
  linear = [c for c in corrs if c in LINEAR_CORRS]
  circular = [c for c in corrs if c in CIRCULAR_CORRS]
  raise RimeSpecificationError(
    f"Header '{header}' mixes linear correlations {_quoted(linear)} and circular "
    f"correlations {_quoted(circular)}: they must be purely linear or "
    f"purely circular"
  )
