"""Pair and tuple counts of events with fewer particles than the tuple are exactly 0.

Correlators divide a sum over distinct k-tuples by their weighted count, both
from inclusion-exclusion over power sums.  An event with fewer than k
particles has no tuple, but the terms cancel only to ~1e-16; where no event
of a class had one, residue over residue gave v_n of any size (Pb+Pb rows of
steep spectra: v2 = -1.2e9, or a plausible ratio that changed with the last
bit).  correlators.tuple_count sets such counts to 0.  Checks:
  - distinct_sum, symmetric_distinct_sum, roles_distinct_sum, flow_pt.distinct
    and distinct_gf, 2 to 12 members, uneven weights, 0 to 14 particles: the
    count equals the explicit one (k! x the elementary symmetric polynomial),
    exactly 0 below k particles and never 0 from k on;
  - counts over two windows that share particles (a particle in both is no
    pair), and sums with harmonics, are left as they are;
  - production path, 2D containers with at most one particle per event above
    2.2 GeV: v2{2} with the reference in the same bin, and flow-vector
    fluctuations, are NaN there and unchanged elsewhere;
  - the perturbation test: nsamples scaled by 1 + 1e-13 x (a random integer
    per event) moves no value by more than 1e-6.
Run: python3 tests/test_tuple_counts.py
"""
import os
import sys
from math import factorial

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

from analysis.correlators import distinct_sum, roles_distinct_sum, symmetric_distinct_sum  # noqa: E402
from analysis.flow_pt import distinct, distinct_gf  # noqa: E402
from analysis.toy_mc import ToyGenConfig, evaluate, generate_events, make_qvector_data  # noqa: E402

results = []


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}")


def particles():
    """Events of 0 to 14 particles: (n,), padded weights / 170 and angles."""
    rng = np.random.default_rng(6)
    n = np.repeat(np.arange(15), 40)
    on = np.arange(14)[None, :] < n[:, None]
    return n, on * rng.uniform(0.2, 1.0, on.shape) / 170.0, rng.uniform(0, 2 * np.pi, on.shape)


def explicit(w, k):
    """sum over distinct ordered k-tuples of prod w: k! e_k(w), without cancellation."""
    e = np.zeros((len(w), k + 1))
    e[:, 0] = 1.0
    for i in range(w.shape[1]):
        e[:, 1:] = e[:, 1:] + w[:, i:i + 1] * e[:, :-1]
    return factorial(k) * e[:, k]


def test_counts():
    n, w, phi = particles()

    def S(h, nP=0, nR=0):                       # every particle is POI and reference
        return (w ** (nP + nR) * np.exp(1j * h * phi)).sum(axis=1)

    def C(h, wins, k=0):
        return S(h, 0, len(wins))
    funcs = [('distinct_sum', k, lambda k=k: distinct_sum(S, (0,) * k, 'P' + 'R' * (k - 1))) for k in (2, 3, 4)]
    funcs += [('symmetric_distinct_sum', 2 * m, lambda m=m: symmetric_distinct_sum(S, 0, m)) for m in (1, 2, 3, 4)]
    funcs += [('roles_distinct_sum', k, lambda k=k: roles_distinct_sum(S, [('P', 0)] + [('R', 0)] * (k - 1)))
              for k in (6, 8)]
    funcs += [('distinct', k, lambda k=k: distinct(C, [('w', 0, 0)] * k)) for k in (2, 3, 4)]
    funcs += [('distinct_gf', k, lambda k=k: distinct_gf(C, [('w', 0, k)])) for k in (2, 6, 8, 12)]
    funcs += [('distinct_gf, two types', 8, lambda: distinct_gf(C, [('w', 0, 5), ('v', 0, 3)]))]
    for name, k, f in funcs:
        got, want = np.real(f()), explicit(w, k)
        few = n < k
        size = explicit(np.repeat(w.sum(axis=1, keepdims=True), 1, axis=1), 1) ** k      # M^k: the terms' size
        check(f'{name}, {k} members: exactly 0 below {k} particles, the explicit count from {k} on',
              np.all(got[few] == 0) and np.all(got[~few] > 0)
              and np.all(np.abs(got - want) <= 1e-7 * want + 1e-10 * size), f'min share {np.min(want[~few] / size[~few]):.1e}')
    two = distinct(lambda h, wins, k=0: ((w * (np.arange(14) < 2)) ** wins.count('a') * w ** wins.count('b')).sum(axis=1)
                   if 'a' in wins else (w ** len(wins)).sum(axis=1), [('a', 0, 0), ('b', 0, 0)])
    a = w * (np.arange(14) < 2)
    want = np.array([sum(a[e, i] * w[e, j] for i in range(14) for j in range(14) if i != j) for e in range(len(w))])
    check('two windows sharing particles: the pairs of different ones',
          np.allclose(two, want, rtol=1e-9, atol=0) and np.all(two[n < 2] == 0))
    z = distinct_sum(S, (2, -2), 'PR')
    check('sums with harmonics are not touched', np.any((n == 1) & (z != 0)) and np.allclose(
        z[n > 5].real, (np.abs(S(2, 0, 1)) ** 2 - (w ** 2).sum(axis=1))[n > 5]))


BINS = [[0.2, 0.6], [0.6, 1.0], [1.0, 1.5], [1.5, 2.2], [2.2, 3.0]]


def _container(perturb=False):
    cfg = ToyGenConfig(n_events=700, mult_mean=1200, mult_sigma=80, seed=77, rap_max=1.0, pt_min=0.2, pt_max=3.0,
                       flow={2: dict(kind='linear', value=0.06, pt0=1.0)})
    ev, tr = generate_events(cfg)
    thin = []
    for e in ev:
        keep = np.ones(len(e['pt']), bool)
        keep[np.flatnonzero(e['pt'] >= 2.2)[1:]] = False
        thin.append({k: x[keep] if np.shape(x)[:1] == keep.shape else x for k, x in e.items()})
    qv = make_qvector_data(thin, tr, n_pt=28, n_harm=5)
    rng = np.random.default_rng(5)
    qv.nsamples = rng.integers(80, 400, len(thin)).astype(float)
    if perturb:
        qv.nsamples = qv.nsamples * (1 + 1e-13 * rng.integers(-9, 10, len(thin)))
    return qv


def _single(b):
    """v2{2} of the particles of one bin with themselves (POI and reference in the bin)."""
    return dict(observable_type='flow_vn', method='cumulant', cumulant_order=2, dimensionality='differential_pT',
                harmonic=2, value_type='v2', hepdata_file='t.yaml', inspire_id='0', version=1,
                particle_id={'species': 'charged'}, centrality={'classes': ['0-30%', '30-100%'],
                                                                'eta': [{'min': -0.9, 'max': 0.9}]},
                flow_reference={'eta': [{'min': -0.8, 'max': 0.8}], 'pT': {'min': b[0], 'max': b[1]}},
                kinematic_range={'eta': {'min': -0.8, 'max': 0.8}, 'pT': {'min': BINS[0][0], 'max': BINS[-1][1],
                                                                          'bin_ranges': BINS}})


def test_production():
    import test_toy_mc_flow_vector_fluct as F
    fluct = {q: F.rec(q, kinematic_range={'eta': {'min': -0.8, 'max': 0.8},
                                          'pT': {'min': 0.2, 'max': 3.0, 'bin_ranges': BINS}},
                      centrality={'classes': ['0-30%', '30-100%'], 'eta': [{'min': -0.9, 'max': 0.9}]},
                      flow_reference={'eta': [{'min': -0.8, 'max': 0.8}], 'pT': {'min': 0.2, 'max': 3.0}})
             for q in ('v_ratio', 'r', 'A_f', 'M_f')}
    a, b = _container(), _container(perturb=True)
    for name, r, thin in [('v2{2}, reference in the thin bin', _single(BINS[-1]), [4]),
                          ('v2{2}, reference in 1.0-1.5 GeV', _single(BINS[2]), [])] + \
                         [(f'flow-vector fluctuations, {q}', r, [4]) for q, r in fluct.items()]:
        va, _ = evaluate(r, qv=a, cent_method='simple', with_jackknife=False)
        vb, _ = evaluate(r, qv=b, cent_method='simple', with_jackknife=False)
        A, B = va.reshape(2, -1), vb.reshape(2, -1)
        ok = [i for i in range(A.shape[1]) if i not in thin]
        if name.startswith('v2{2}, reference in the thin'):       # no reference pair at all: undefined everywhere
            check(f'{name}: undefined, perturbed or not', np.isnan(A).all() and np.isnan(B).all(), f'{A[:, -1]} {B[:, -1]}')
            continue
        check(f'{name}: ' + ('no pair in the thin bin, undefined there; the others defined' if thin else 'defined'),
              np.isnan(A[:, thin]).all() and np.isfinite(A[:, ok]).all(), f'{np.round(A[0], 4)}')
        check(f'{name}: unmoved by 1e-13 in nsamples', np.allclose(A, B, rtol=1e-6, atol=0, equal_nan=True))


if __name__ == '__main__':
    for t in (test_counts, test_production):
        print(t.__name__)
        t()
    print(f'\n{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
