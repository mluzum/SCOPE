"""v_n^2{2} in bins of the pair |Delta eta| (dimensionality differential_delta_eta).

STAR's v_3^2{2}(Delta eta) (1414638): <cos n(phi_1 - phi_2)> over the
distinct charged pairs of |eta| < 1 in each |Delta eta| bin, events
weighted by their pairs.  On 3D containers the pairs of eta cells i, j are
weighted by the fraction of their particle pairs in the bin
(QGridData.pair_deta_fractions, uniform within cells).  Checks:
  - the fractions equal a Monte Carlo of uniform pairs, and bins tiling
    [0, the window's extent] sum to 1;
  - the pair-weighted sum over such bins equals the distinct-pair c_n{2}
    of the window exactly (3D);
  - a plane that turns with eta (ToyGenConfig.plane_eta_twist) makes the
    correlation fall with |Delta eta|: equal to a particle-level estimator
    within errors per bin; without the twist the bins agree with c_n{2};
  - 2D (boost-invariant): every bin the window's c_n{2};
  - the record checks (square stated, charged, bins within the window).
Run: python3 tests/test_toy_mc_pair_deta.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis.dispatcher import extract_measurement_params, resolve  # noqa: E402
from analysis.pipeline_dispatch import PIPELINE_DISPATCH  # noqa: E402
from analysis.qvector import QGridData  # noqa: E402
from analysis.toy_mc import ToyGenConfig, evaluate, generate_events, make_qgrid_data, make_qvector_data  # noqa: E402

results = []
_CACHE = {}
EDGES = [0.0, 0.1, 0.3, 0.6, 1.0, 1.4, 2.0]


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}")


def fx(twist):
    if twist not in _CACHE:
        cfg = ToyGenConfig(n_events=500, mult_mean=1500, mult_sigma=150, seed=43, rap_max=2.5, pt_min=0.2, pt_max=3.0,
                           flow={2: dict(kind='const', value=0.06), 3: dict(kind='const', value=0.04)},
                           plane_eta_twist={3: 0.6} if twist else None)
        ev, tr = generate_events(cfg)
        _CACHE[twist] = (ev, tr, make_qgrid_data(ev, tr, n_eta=40, n_pt=14, n_harm=5, eta_half=3.0))
    return _CACHE[twist]


def rec(edges=EDGES, eta=1.0, harmonic=3, **kw):
    r = {'observable_type': 'flow_vn', 'method': 'cumulant', 'cumulant_order': 2, 'harmonic': harmonic,
         'value_type': 'v_3^2{2}', 'hepdata_file': 'toy.yaml', 'inspire_id': '0', 'version': 1,
         'particle_id': {'species': 'charged'},
         'centrality': {'classes': ['0-100%'], 'eta': [{'min': -3.0, 'max': -2.4}, {'min': 2.4, 'max': 3.0}]},
         'kinematic_range': {'eta': {'min': -eta, 'max': eta}, 'pT': {'min': 0.2, 'max': 3.0},
                             'delta_eta': {'min': edges[0], 'max': edges[-1], 'bins': list(edges)}},
         'cumulant_combination': {'kind': 'square', 'orders': [2]},
         'dimensionality': 'differential_delta_eta'}
    r.update(kw)
    return r


def integrated(harmonic=3, eta=1.0):
    r = rec(harmonic=harmonic, eta=eta)
    r['kinematic_range'].pop('delta_eta')
    r['dimensionality'] = 'integrated'
    return r


def run(r, grid=None, qv=None, jk=True):
    v, e = evaluate(r, grid=grid, qv=qv, cent_method='simple', with_jackknife=jk)
    return np.atleast_1d(v), (np.atleast_1d(e) if jk else None)


def test_fractions():
    g = QGridData(Qn=np.zeros((1, 8, 2, 2), complex), eta_edges=np.array([-1.0, -0.8, -0.5, -0.4, 0.0, 0.3, 0.4, 0.8, 1.0]),
                  pt_edges=np.array([0.0, 1.0, 2.0]), cent_mult=np.ones(1), nsamples=np.ones(1))
    rng = np.random.default_rng(1)
    e = g.eta_edges
    worst = 0.0
    for lo, hi in ((0.0, 0.05), (0.05, 0.3), (0.3, 0.7), (0.7, 2.0)):
        F = g.pair_deta_fractions(lo, hi)
        for i, j in ((0, 0), (0, 1), (1, 3), (2, 5), (3, 3), (4, 6), (0, 7)):
            x = rng.uniform(e[i], e[i + 1], 200000)
            y = rng.uniform(e[j], e[j + 1], 200000)
            d = np.abs(x - y)
            worst = max(worst, abs(F[i, j] - np.mean((d > lo) & (d <= hi))))
    check(f'bin fractions = Monte Carlo (unequal cells; worst {worst:.4f})', worst < 0.005)
    S = sum(g.pair_deta_fractions(lo, hi) for lo, hi in zip(EDGES[:-1], EDGES[1:]))
    check('bins tiling [0, 2] sum to 1 for every pair of cells', np.allclose(S, 1.0, atol=1e-12))


def test_sum_rule():
    """Pair-weighted sum over bins tiling [0, 2] = the distinct-pair c_3{2} of |eta| < 1."""
    _, _, g = fx(True)
    p = extract_measurement_params(rec())
    d = PIPELINE_DISPATCH['vn2_pair_deta']['prepare_data_3d'](g, p)
    w = np.ones(d['N'].shape[0])
    c_bins = (w @ d['N']).sum() / (w @ d['D']).sum()
    v, _ = run(integrated(), grid=g, jk=False)
    c2 = v[0]                                   # the integrated square record: c_3{2}
    check(f'sum over bins = c_3{{2}} of the window ({c_bins:.4e} vs {c2:.4e})', abs(c_bins - c2) < 1e-12 * abs(c2) + 1e-15)


def particle_level(events, edges, n=3, eta_max=1.0):
    """<cos n Delta phi> over distinct pairs per |Delta eta| bin, summed over
    events (pair-count weights)."""
    nb = len(edges) - 1
    num, den = np.zeros(nb), np.zeros(nb)
    for e in events:
        s = (np.abs(e['eta']) < eta_max) & (e['pt'] > 0.2) & (e['pt'] < 3.0)
        eta, phi = np.asarray(e['eta'])[s], np.asarray(e['phi'])[s]
        o = np.argsort(eta)
        eta, z = eta[o], np.exp(1j * n * phi[o])
        cz = np.concatenate([[0], np.cumsum(z)])
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            # partners j > a with lo < eta_j - eta_a <= hi (both orders: x2)
            j0 = np.searchsorted(eta, eta + lo, side='right')
            j1 = np.searchsorted(eta, eta + hi, side='right')
            j0 = np.maximum(j0, np.arange(len(eta)) + 1)
            j1 = np.maximum(j1, j0)
            num[b] += 2 * np.real(np.sum(np.conj(z) * (cz[j1] - cz[j0])))
            den[b] += 2 * np.sum(j1 - j0)
    return num / den


def test_twist():
    ev, _, g = fx(True)
    v, e = run(rec(), grid=g)
    pl = particle_level(ev, EDGES)
    pull = (v - pl) / e
    check(f'= particle-level pairs per bin within errors (pulls {np.round(pull, 2)})', np.all(np.abs(pull) < 3))
    ev0, _, g0 = fx(False)
    v0, e0 = run(rec(), grid=g0)
    vi, _ = run(integrated(), grid=g0, jk=False)
    c2 = vi[0]
    check(f'no twist: every bin = c_3{{2}} within errors ({np.round(v0 * 1e4, 2)} vs {c2 * 1e4:.2f} x1e-4)',
          np.all(np.abs(v0 - c2) < 3 * e0))
    # the same events' flow magnitudes, the plane turned with eta: the
    # correlation of pairs |Delta eta| > 0.6 falls well below the untwisted one
    d = v0[3:].mean() - v[3:].mean()
    err = np.sqrt(np.sum(e0[3:] ** 2) + np.sum(e[3:] ** 2)) / 3
    check(f'twisted plane: far pairs decorrelate ({np.round(v * 1e4, 2)} x1e-4; far bins '
          f'{d * 1e4:.2f} +- {err * 1e4:.2f} x1e-4 below the untwisted)', d > 5 * err)


def test_2d():
    cfg = ToyGenConfig(n_events=300, mult_mean=1200, mult_sigma=120, seed=5, rap_max=2.5, pt_min=0.2, pt_max=3.0,
                       flow={2: dict(kind='const', value=0.06), 3: dict(kind='const', value=0.04)})
    ev, tr = generate_events(cfg)
    qv = make_qvector_data(ev, tr)
    v, _ = run(rec(), qv=qv, jk=False)
    vi, _ = run(integrated(), qv=qv, jk=False)
    c2 = vi[0]
    check(f'2D: every bin = the window c_3{{2}} ({c2:.4e})', np.allclose(v, c2, rtol=1e-12, atol=0))


def test_refusals():
    def refused(r):
        try:
            resolve(r)
        except ValueError:
            return True
        return False
    check('resolves to vn2_pair_deta', resolve(rec())['compute'] == 'vn2_pair_deta')
    no_sq = rec()
    no_sq.pop('cumulant_combination')
    wide = rec(edges=[0.0, 1.0, 2.5])
    check('refused: no square stated; bins beyond the window; identified; a gap',
          refused(no_sq) and refused(wide) and refused(rec(particle_id={'species': 'pi+'}))
          and refused(rec(eta_gap=0.5)))
    r = rec(edges=[0.0, 0.2, 0.4])
    r['kinematic_range']['eta'] = {'min': -0.1, 'max': 0.1}
    check('bins wider than a 0.2 window refused', refused(r))


if __name__ == '__main__':
    for t in (test_fractions, test_sum_rule, test_twist, test_2d, test_refusals):
        print(t.__name__)
        t()
    print(f'\n{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
