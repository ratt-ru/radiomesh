import numpy as np
import pytest

from radiomesh.rime import (
  CORR_TO_STOKES_ADJOINT_CONV,
  CORR_TO_STOKES_CONV,
  STOKES_TO_CORR_CONV,
)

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


def _random_complex(rng, names):
  return {n: rng.normal() + 1j * rng.normal() for n in names}


@pytest.mark.parametrize("feed", ["linear", "circular"])
def test_the_adjoint_is_codexs_conversion_without_the_half(feed, rng):
  corrs = _random_complex(rng, FEED_CORRS[feed])
  adjoint = _to_stokes(CORR_TO_STOKES_ADJOINT_CONV, corrs, feed)
  codex = _to_stokes(CORR_TO_STOKES_CONV, corrs, feed)
  assert adjoint.keys() == codex.keys() == {"I", "Q", "U", "V"}
  for s in adjoint:
    np.testing.assert_allclose(adjoint[s], 2 * codex[s], rtol=1e-14)


@pytest.mark.parametrize("feed", ["linear", "circular"])
def test_the_adjoint_is_the_conjugate_transpose_of_stokes_to_correlations(feed, rng):
  # <T s, c> == <s, T^H c> for complex s and c
  stokes = _random_complex(rng, "IQUV")
  corrs = _random_complex(rng, FEED_CORRS[feed])
  forward = _forward(stokes)
  adjoint = _to_stokes(CORR_TO_STOKES_ADJOINT_CONV, corrs, feed)
  lhs = sum(np.conj(forward[c]) * corrs[c] for c in FEED_CORRS[feed])
  rhs = sum(np.conj(stokes[s]) * adjoint[s] for s in "IQUV")
  np.testing.assert_allclose(lhs, rhs, rtol=1e-14)


@pytest.mark.parametrize("feed", ["linear", "circular"])
def test_codexs_conversion_inverts_stokes_to_correlations(feed, rng):
  stokes = _random_complex(rng, "IQUV")
  recovered = _to_stokes(CORR_TO_STOKES_CONV, _forward(stokes), feed)
  for s in "IQUV":
    np.testing.assert_allclose(recovered[s], stokes[s], rtol=1e-14)
