import subprocess
import sys

import numpy as np
import pytest

from radiomesh.rime import (
  CORR_TO_STOKES_ADJOINT_CONV,
  CORR_TO_STOKES_CONV,
  STOKES_TO_CORR_CONV,
  CompiledRime,
  RimeSpecificationError,
  Term,
  compile_rime,
)


class G:
  pass


class K:
  pass


class B:
  pass


class E:
  pass


DEFAULTS = {"G": G, "K": K, "B": B}


def chain(*items):
  """The expected chain: "Gp" is Term("G", "p"), and a tuple is the group"""

  def term(t):
    return Term(t[0], t[1:])

  return tuple(tuple(map(term, i)) if isinstance(i, tuple) else term(i) for i in items)


def test_a_full_stokes_to_linear_spec_compiles():
  compiled = compile_rime(
    "[Gp, (Kpq, Bpq), Gq]: [I, Q, U, V] -> [XX, XY, YX, YY]",
    {},
    DEFAULTS,
    "forward",
  )
  assert compiled == CompiledRime(
    bindings={"G": G, "K": K, "B": B},
    chain=chain("Gp", ("Kpq", "Bpq"), "Gq"),
    inputs=("I", "Q", "U", "V"),
    outputs=("XX", "XY", "YX", "YY"),
    direction="forward",
    feed_type="linear",
  )


def test_the_callers_terms_win_over_the_defaults():
  compiled = compile_rime(
    "[Gp, (Ep, Kpq, Bpq, Eq), Gq]: [I, Q, U, V] -> [XX, XY, YX, YY]",
    {"G": E, "E": E},
    DEFAULTS,
    "forward",
  )
  assert compiled.bindings == {"G": E, "E": E, "K": K, "B": B}
  assert compiled.chain == chain("Gp", ("Ep", "Kpq", "Bpq", "Eq"), "Gq")


def test_defaults_the_spec_leaves_out_are_not_bound():
  compiled = compile_rime("[Gp, Gq]: [I, Q] -> [XX]", {}, DEFAULTS, "forward")
  assert compiled.bindings == {"G": G}


@pytest.mark.parametrize(
  "rime, inputs, outputs, feed_type",
  [
    ("[Gp, Kpq, Gq]: [I, Q] -> [XX, YY]", ("I", "Q"), ("XX", "YY"), "linear"),
    ("[Gp, Kpq, Gq]: [I, V] -> [RR, LL]", ("I", "V"), ("RR", "LL"), "circular"),
    ("[Gp, Kpq, Gq]: [Q, I] -> [YY, XX]", ("Q", "I"), ("YY", "XX"), "linear"),
    ("[Gp, Kpq, Gq]: [v, u] -> [xy]", ("V", "U"), ("XY",), "linear"),
    (
      "[Gp, Kpq, Gq]: [V, U, Q, I] -> [LL, LR, RL, RR]",
      ("V", "U", "Q", "I"),
      ("LL", "LR", "RL", "RR"),
      "circular",
    ),
  ],
)
def test_feasible_subsets_compile_in_the_order_written(
  rime, inputs, outputs, feed_type
):
  compiled = compile_rime(rime, {}, DEFAULTS, "forward")
  assert (compiled.inputs, compiled.outputs) == (inputs, outputs)
  assert compiled.feed_type == feed_type


@pytest.mark.parametrize(
  "rime, expected",
  [
    ("[Gp, (Bpq), Gq]", chain("Gp", ("Bpq",), "Gq")),
    ("[Gp, (Kpq), Gq]", chain("Gp", ("Kpq",), "Gq")),
    ("[Gp, Gq]", chain("Gp", "Gq")),
    ("[]", ()),
  ],
)
def test_no_term_is_required(rime, expected):
  compiled = compile_rime(f"{rime}: [I, Q] -> [XX, YY]", {}, DEFAULTS, "forward")
  assert compiled.chain == expected


def raises(match):
  return pytest.raises(RimeSpecificationError, match=match)


@pytest.mark.parametrize(
  "chain, named",
  [
    ("[Gq, Gp]", "Gp"),
    ("[Gp, Kpq, Gq, Bpq]", "Bpq"),
    ("[Gp, (Kpq, Ep), Eq, Gq]", "Ep"),
    ("[Kpq, Gq, Gp]", "Gp"),
  ],
)
def test_terms_must_be_ordered_p_pq_q(chain, named):
  with raises(f"Term '{named}' follows"):
    compile_rime(f"{chain}: [I, Q] -> [XX]", {}, DEFAULTS | {"E": E}, "forward")


@pytest.mark.parametrize(
  "chain, named",
  [
    ("[Gp, Kpq]", "Gp"),
    ("[Kpq, Gq]", "Gq"),
    ("[Gp, Ep, Gq, Eq]", "Gp"),
    ("[Gp, Ep, Gq]", "Ep"),
    ("[Gp, Eq]", "Gp"),
  ],
)
def test_p_terms_must_mirror_q_terms(chain, named):
  with raises(f"'{named}'.*mirror"):
    compile_rime(f"{chain}: [I, Q] -> [XX]", {}, DEFAULTS | {"E": E}, "forward")


@pytest.mark.parametrize(
  "chain, terms, named",
  [
    ("[Gp, (Ep, Kpq, Eq), Gq]", {}, "E"),
    ("[Gp, Zpq, Gq]", {"E": E}, "Z"),
  ],
)
def test_every_symbol_must_be_bound(chain, terms, named):
  with raises(f"'{named}'.*bound"):
    compile_rime(f"{chain}: [I, Q] -> [XX]", terms, DEFAULTS, "forward")


def test_no_symbol_is_bound_without_defaults():
  with raises("'G'.*bound"):
    compile_rime("[Gp, Gq]: [I, Q] -> [XX]", {}, {}, "forward")


@pytest.mark.parametrize(
  "header, named",
  [
    ("[I, Q, U, V] -> [XX, RR]", "'XX'.*'RR'"),
    ("[I, Q, U, V] -> [LL, XY]", "'XY'.*'LL'"),
  ],
)
def test_correlations_must_be_purely_linear_or_circular(header, named):
  with raises(f"{named}.*linear.*circular"):
    compile_rime(f"[Gp, Gq]: {header}", {}, DEFAULTS, "forward")


@pytest.mark.parametrize(
  "header, named",
  [
    ("[I, Q, U, V] -> [XX, XY, YX, YY]", r"\[I, Q, U, V\] -> \[XX, XY, YX, YY\]"),
    ("[I] -> [RR]", r"\[I\] -> \[RR\]"),
  ],
)
def test_a_forward_header_raises_when_the_direction_is_adjoint(header, named):
  with raises(f"{named}.*forward.*adjoint"):
    compile_rime(f"[Gp, Gq]: {header}", {}, DEFAULTS, "adjoint")


def test_an_adjoint_header_raises_when_the_direction_is_forward():
  with raises(r"\[XX, YY\] -> \[I, Q\].*adjoint.*forward"):
    compile_rime("[Gp, Gq]: [XX, YY] -> [I, Q]", {}, DEFAULTS, "forward")


def test_a_full_linear_to_stokes_spec_compiles_adjoint():
  compiled = compile_rime(
    "[Gp, (Kpq, Bpq), Gq]: [XX, XY, YX, YY] -> [I, Q, U, V]",
    {},
    DEFAULTS,
    "adjoint",
  )
  assert compiled == CompiledRime(
    bindings={"G": G, "K": K, "B": B},
    chain=chain("Gp", ("Kpq", "Bpq"), "Gq"),
    inputs=("XX", "XY", "YX", "YY"),
    outputs=("I", "Q", "U", "V"),
    direction="adjoint",
    feed_type="linear",
  )


@pytest.mark.parametrize(
  "header, named",
  [
    ("[I] -> [XX, YY]", r"'XX'.*\('I', 'Q'\)"),
    ("[I, Q] -> [XX, XY]", r"'XY'.*\('U', 'V'\)"),
    ("[I, Q, U] -> [XY]", r"'XY'.*\('U', 'V'\)"),
    ("[V] -> [RR]", r"'RR'.*\('I', 'V'\)"),
    ("[I, V] -> [RR, RL]", r"'RL'.*\('Q', 'U'\)"),
  ],
)
def test_every_output_must_be_built_from_the_inputs(header, named):
  with raises(named):
    compile_rime(f"[Gp, Gq]: {header}", {}, DEFAULTS, "forward")


def test_the_feasibility_check_follows_the_conversion_table():
  for corr, pairs in STOKES_TO_CORR_CONV.items():
    for pair in pairs:
      compiled = compile_rime(f"[]: [{', '.join(pair)}] -> [{corr}]", {}, {}, "forward")
      assert compiled.outputs == (corr,)


@pytest.mark.parametrize(
  "rime, named",
  [
    ("[Gp, Gq] [I] -> [XX]", "not of the form"),
    ("[Gp, Gq]: [I, Q] [XX]", "not of the form"),
    ("[Gp, Gq: [I, Q] -> [XX]", "isn't a list"),
    ("Gp: [I, Q] -> [XX]", "bracketed list"),
    ("[Gp, 1, Gq]: [I, Q] -> [XX]", "'1'"),
    ("[Gp, (Kpq, (Bpq, Ep)), Gq]: [I, Q] -> [XX]", r"\(Bpq, Ep\)"),
    ("[(Gp, Ep), (Eq, Gq)]: [I, Q] -> [XX]", "more than one group"),
    ("[Gpx, Gq]: [I, Q] -> [XX]", "'Gpx'"),
    ("[gp, gq]: [I, Q] -> [XX]", "'gp'"),
    ("[Gp, Gq]: [(I, Q)] -> [XX]", "can't hold a group"),
    ("[Gp, Gq]: [I, Q, P] -> [XX]", "'P'"),
    ("[Gp, Gq]: [I, Q, I] -> [XX]", "repeats 'I'"),
    ("[Gp, Gq]: [I, Q] -> []", "empty"),
    ("[Gp, Gq]: [I, XX] -> [XX]", "mixes Stokes parameters and correlations"),
    ("[Gp, Gq]: [I, Q] -> [I]", "no correlations"),
  ],
)
def test_malformed_specs_raise(rime, named):
  with raises(named):
    compile_rime(rime, {}, DEFAULTS, "forward")


@pytest.mark.parametrize(
  "rime, expected",
  [
    ("[(Gp, Kpq, Gq)]", chain(("Gp", "Kpq", "Gq"))),
    ("[Gp, (Lp, Kpq, Bpq, Lq), Gq]", chain("Gp", ("Lp", "Kpq", "Bpq", "Lq"), "Gq")),
    ("[Gp, Mpq, (Lp, Kpq, Lq), Gq]", chain("Gp", "Mpq", ("Lp", "Kpq", "Lq"), "Gq")),
    ("[Gp, (Lp, Kpq, Lq), Mpq, Gq]", chain("Gp", ("Lp", "Kpq", "Lq"), "Mpq", "Gq")),
    ("[Gp, Mpq, Gq]", chain("Gp", "Mpq", "Gq")),
    ("[Gp, Kpq, Gq]", chain("Gp", "Kpq", "Gq")),
    ("[Gp, (Gp, Kpq, Gq), Gq]", chain("Gp", ("Gp", "Kpq", "Gq"), "Gq")),
  ],
)
def test_the_chain_keeps_the_group_in_place(rime, expected):
  terms = {s: s for s in "GLKBM"}
  compiled = compile_rime(f"{rime}: [I, Q] -> [XX]", terms, {}, "forward")
  assert compiled.chain == expected


@pytest.mark.parametrize(
  "rime, named",
  [
    ("[Gp, (Lp, Kpq), Lq, Gq]", "'Lq'.*mirror"),
    ("[Gp, Lp, (Kpq, Lq), Gq]", "'Lp'.*mirror"),
    ("[Gp, (Kpq), Lp, Lq, Gq]", "'Lp' follows the group"),
    ("[Gp, Gq, (Kpq)]", "group follows 'Gq'"),
    ("[Gp, (Kpq, Lp), Gq]", "'Lp' follows 'Kpq'"),
    ("[Gp, (), Gq]", "empty"),
  ],
)
def test_each_level_is_ordered_and_mirrored_on_its_own(rime, named):
  terms = {s: s for s in "GLK"}
  with raises(named):
    compile_rime(f"{rime}: [I, Q] -> [XX]", terms, {}, "forward")


def test_the_package_loads_only_the_spec_modules():
  code = (
    "import sys, radiomesh.rime; "
    "print(sorted(m for m in sys.modules if m.startswith('radiomesh.rime')))"
  )
  out = subprocess.run(
    [sys.executable, "-c", code], capture_output=True, text=True, check=True
  )
  assert out.stdout.strip() == str(
    ["radiomesh.rime", "radiomesh.rime.conversion", "radiomesh.rime.specification"]
  )


def test_the_direction_must_be_forward_or_adjoint():
  with raises("'sideways'.*'forward'.*'adjoint'"):
    compile_rime("[Gp, Gq]: [I, Q] -> [XX]", {}, DEFAULTS, "sideways")  # type: ignore[arg-type]


@pytest.mark.parametrize("group", ["(Kpq)", "( Kpq )", "(Kpq,)"])
def test_a_one_term_group_needs_no_trailing_comma(group):
  compiled = compile_rime(f"[Gp, {group}, Gq]: [I, Q] -> [XX]", {}, DEFAULTS, "forward")
  assert compiled.chain == chain("Gp", ("Kpq",), "Gq")


@pytest.mark.parametrize(
  "rime, named",
  [
    ("[(Gp), (Gq)]: [I, Q] -> [XX]", "more than one group"),
    ("[Gp, Gq]: [(I), Q] -> [XX]", "can't hold a group"),
  ],
)
def test_a_one_term_group_counts_as_a_group(rime, named):
  with raises(named):
    compile_rime(rime, {}, DEFAULTS, "forward")


@pytest.mark.parametrize(
  "header, named",
  [
    ("[XX] -> [I]", r"'I'.*\('XX', 'YY'\)"),
    ("[XX, YY] -> [I, U]", r"'U'.*\('XY', 'YX'\)"),
    ("[XY] -> [V]", r"'V'.*\('XY', 'YX'\)"),
    ("[RR, LL] -> [Q]", r"'Q'.*\('RL', 'LR'\)"),
    ("[RL, LR] -> [V]", r"'V'.*\('RR', 'LL'\)"),
  ],
)
def test_every_stokes_output_must_be_built_from_the_correlations(header, named):
  with raises(named):
    compile_rime(f"[Gp, Gq]: {header}", {}, DEFAULTS, "adjoint")


@pytest.mark.parametrize("direction", ["forward", "adjoint"])
@pytest.mark.parametrize(
  "header, named",
  [
    ("[XX, YY] -> [XX, XY]", "'XY'"),
    ("[RR] -> [LL, RR]", "'LL'"),
  ],
)
def test_correlation_outputs_must_be_among_the_correlation_inputs(
  header, named, direction
):
  with raises(f"{named}.*must be among its inputs"):
    compile_rime(f"[Gp, Gq]: {header}", {}, DEFAULTS, direction)


@pytest.mark.parametrize(
  "header, inputs, outputs, feed_type",
  [
    ("[XX, YY] -> [I, Q]", ("XX", "YY"), ("I", "Q"), "linear"),
    ("[YX, XY] -> [V, U]", ("YX", "XY"), ("V", "U"), "linear"),
    ("[XX, XY, YX, YY] -> [U]", ("XX", "XY", "YX", "YY"), ("U",), "linear"),
    ("[RR, LL] -> [I, V]", ("RR", "LL"), ("I", "V"), "circular"),
    (
      "[LL, LR, RL, RR] -> [V, U, Q, I]",
      ("LL", "LR", "RL", "RR"),
      ("V", "U", "Q", "I"),
      "circular",
    ),
  ],
)
def test_feasible_correlations_to_stokes_subsets_compile_in_the_order_written(
  header, inputs, outputs, feed_type
):
  compiled = compile_rime(f"[Gp, Kpq, Gq]: {header}", {}, DEFAULTS, "adjoint")
  assert (compiled.inputs, compiled.outputs) == (inputs, outputs)
  assert compiled.feed_type == feed_type


@pytest.mark.parametrize("direction", ["forward", "adjoint"])
def test_a_correlations_to_correlations_spec_compiles_in_either_direction(direction):
  compiled = compile_rime(
    "[Gp, (Kpq, Bpq), Gq]: [XX, XY, YX, YY] -> [XX, XY, YX, YY]",
    {},
    DEFAULTS,
    direction,
  )
  assert compiled == CompiledRime(
    bindings={"G": G, "K": K, "B": B},
    chain=chain("Gp", ("Kpq", "Bpq"), "Gq"),
    inputs=("XX", "XY", "YX", "YY"),
    outputs=("XX", "XY", "YX", "YY"),
    direction=direction,
    feed_type="linear",
  )


@pytest.mark.parametrize("direction", ["forward", "adjoint"])
@pytest.mark.parametrize(
  "header, inputs, outputs, feed_type",
  [
    ("[XX, YY] -> [YY, XX]", ("XX", "YY"), ("YY", "XX"), "linear"),
    ("[RR, RL, LR, LL] -> [RL]", ("RR", "RL", "LR", "LL"), ("RL",), "circular"),
  ],
)
def test_correlations_to_correlations_subsets_compile_in_the_order_written(
  header, inputs, outputs, feed_type, direction
):
  compiled = compile_rime(f"[Gp, Gq]: {header}", {}, DEFAULTS, direction)
  assert (compiled.inputs, compiled.outputs) == (inputs, outputs)
  assert compiled.feed_type == feed_type


@pytest.mark.parametrize(
  "header, direction, named",
  [
    ("[XX, YY] -> [RR, LL]", "forward", "'XX', 'YY'.*'RR', 'LL'"),
    ("[RR, LL] -> [XX]", "adjoint", "'XX'.*'RR', 'LL'"),
    ("[XX, YY, RR, LL] -> [I]", "adjoint", "'XX', 'YY'.*'RR', 'LL'"),
  ],
)
def test_correlations_on_both_sides_must_share_a_feed_type(header, direction, named):
  with raises(f"{named}.*purely linear or purely circular"):
    compile_rime(f"[Gp, Gq]: {header}", {}, DEFAULTS, direction)


FEED_CORRS = {
  "linear": ("XX", "XY", "YX", "YY"),
  "circular": ("RR", "RL", "LR", "LL"),
}


def _forward(stokes):
  """Correlations from Stokes values, by STOKES_TO_CORR_CONV"""
  return {
    c: fn(*(stokes[s] for s in pair))
    for c, conv in STOKES_TO_CORR_CONV.items()
    for pair, fn in conv.items()
  }


def _to_stokes(table, corrs, feed):
  """Stokes values from one feed's correlations, by ``table``"""
  return {
    s: fn(*(corrs[c] for c in pair))
    for s, conv in table.items()
    for pair, fn in conv.items()
    if set(pair) <= set(FEED_CORRS[feed])
  }


@pytest.fixture
def rng():
  return np.random.default_rng(42)


def _complex(rng, names):
  return {n: rng.normal() + 1j * rng.normal() for n in names}


@pytest.mark.parametrize("feed", ["linear", "circular"])
def test_the_adjoint_is_codexs_conversion_without_the_half(feed, rng):
  corrs = _complex(rng, FEED_CORRS[feed])
  adjoint = _to_stokes(CORR_TO_STOKES_ADJOINT_CONV, corrs, feed)
  codex = _to_stokes(CORR_TO_STOKES_CONV, corrs, feed)
  assert adjoint.keys() == codex.keys() == {"I", "Q", "U", "V"}
  for s in adjoint:
    np.testing.assert_allclose(adjoint[s], 2 * codex[s], rtol=1e-14)


@pytest.mark.parametrize("feed", ["linear", "circular"])
def test_the_adjoint_is_the_conjugate_transpose_of_stokes_to_correlations(feed, rng):
  # <T s, c> == <s, T^H c> for complex s and c
  stokes = _complex(rng, "IQUV")
  corrs = _complex(rng, FEED_CORRS[feed])
  forward = _forward(stokes)
  adjoint = _to_stokes(CORR_TO_STOKES_ADJOINT_CONV, corrs, feed)
  lhs = sum(np.conj(forward[c]) * corrs[c] for c in FEED_CORRS[feed])
  rhs = sum(np.conj(stokes[s]) * adjoint[s] for s in "IQUV")
  np.testing.assert_allclose(lhs, rhs, rtol=1e-14)


@pytest.mark.parametrize("feed", ["linear", "circular"])
def test_codexs_conversion_inverts_stokes_to_correlations(feed, rng):
  stokes = _complex(rng, "IQUV")
  recovered = _to_stokes(CORR_TO_STOKES_CONV, _forward(stokes), feed)
  for s in "IQUV":
    np.testing.assert_allclose(recovered[s], stokes[s], rtol=1e-14)
