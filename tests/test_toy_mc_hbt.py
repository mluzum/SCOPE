"""Identical-pion femtoscopy from per-event HBT pair sums (observable_type
femtoscopy; pipeline key femtoscopy; analysis/hbt.py).

Checks, through the toy harness (the production prepare, weights and
jackknife):
  - particle level, a Gaussian source (each pion an emission point drawn
    in its own LCMS, the sums built as the chain builds them): the 3D fit
    gives the source's R_out, R_side, R_long in every K_T bin and class;
  - particle level, azimuthally sensitive radii: R^2_side, R^2_out and
    R^2_out-side oscillating with 2(phi - Psi_2) are recovered from the
    event planes of the container's own Q-vectors and the 12 lab azimuth
    bins (mean, amplitudes, a ratio, R^2 at angles), each times the plane
    resolution <cos 2(Psi_Q - Psi)>; no oscillation without one;
  - analytic sums: K_T bins on the model's edges are the fit of the
    pair-weighted sum of their bins; a bin off the edges, an m_T bin and a
    point are interpolated linearly in m_T; a 1D Levy correlation function
    gives its R and alpha exactly;
  - the container: HBTSums validation, save/load with QVectorData, the
    simulation-package 'hbt' field;
  - refusals: lambda, R_inv, a pair-rest-frame record, kaon pairs, a fit
    without its q range, a container without sums, R2_out_side or
    R2_out_long without its cross term;
  - 3D containers (sums in bins of the pions' rapidity, HBTSums3D): a
    source whose R_long and out-long tilt change with y gives each
    rapidity window its own radii and R^2_ol (+, 0, - forward, mid,
    backward), the azimuthal radii from the 3D grid's planes, a window's
    sums the sums of its bins; refused: an eta window, a window off the
    edges, sums that are not rapidity-binned, a 3D container without sums.
Run: python3 tests/test_toy_mc_hbt.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis import hbt  # noqa: E402
from analysis import toy_mc  # noqa: E402
from analysis.dispatcher import resolve  # noqa: E402
from analysis.toy_mc import evaluate, record_femtoscopy  # noqa: E402


def check(name, ok, detail=''):
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        raise AssertionError(f'{name}: {detail}')


_CACHE = {}


def _toy(kind):
    if kind in _CACHE:
        return _CACHE[kind]
    flow = {2: dict(kind='const', value=0.15)}
    cfg = toy_mc.ToyGenConfig(n_events=300, mult_mean=2500, mult_sigma=600, flow=flow,
                              seed=3 if kind == 'gauss' else 5)
    ev, tr = toy_mc.generate_events(cfg)
    qv = toy_mc.make_qvector_data(ev, tr)
    if kind == 'gauss':
        def src(pt, d):
            c = np.zeros((len(pt), 3, 3))
            c[:, 0, 0], c[:, 1, 1], c[:, 2, 2] = 25.0, 16.0, 36.0
            return c
    elif kind == 'az':
        def src(pt, d):
            c = np.zeros((len(pt), 3, 3))
            c[:, 0, 0] = 25.0 + 2 * (-2.5) * np.cos(2 * d)
            c[:, 1, 1] = 16.0 + 2 * 1.6 * np.cos(2 * d)
            c[:, 2, 2] = 36.0
            c[:, 0, 1] = c[:, 1, 0] = 2 * 1.0 * np.sin(2 * d)
            return c
    else:                                                   # 'flat': no plane dependence
        def src(pt, d):
            c = np.zeros((len(pt), 3, 3))
            c[:, 0, 0], c[:, 1, 1], c[:, 2, 2] = 25.0, 16.0, 36.0
            return c
    qv.hbt = toy_mc.make_hbt_sums(ev, tr, src, harmonic=2, kt_edges=(0.15, 0.25, 0.35, 0.45, 0.60),
                                  seed=11)
    _CACHE[kind] = (qv, tr)
    return qv, tr


def test_gaussian_source():
    qv, _ = _toy('gauss')
    for vt, R in (('R_out', 5.0), ('R_side', 4.0), ('R_long', 6.0)):
        v, e = evaluate(record_femtoscopy(vt), qv=qv)
        pull = np.abs(v - R) / e
        check(f'{vt}: the source radius in every K_T bin and class', np.all(np.abs(v / R - 1) < 0.02)
              and np.all(pull < 4) and np.all(e > 0), f'{np.round(v, 3)} +- {np.round(e, 3)} (input {R})')
    v, e = evaluate(record_femtoscopy('R_out_over_R_side'), qv=qv)
    check('R_out / R_side', np.all(np.abs(v / 1.25 - 1) < 0.02), f'{np.round(v, 3)}')
    v, e = evaluate(record_femtoscopy('R2_side'), qv=qv)
    check('R2_side (fm^2)', np.all(np.abs(v / 16 - 1) < 0.04), f'{np.round(v, 2)}')


def test_azimuthal():
    qv, tr = _toy('az')
    psiQ = np.angle(hbt._plane_vectors(qv, 2, {'eta': (-1, 1), 'pT': (0.15, 2.0)})) / 2
    res = float(np.mean(np.cos(2 * (psiQ - tr['psi'][2]))))
    base = dict(harmonic=2, plane=dict(eta=dict(min=-1, max=1), pT=dict(min=0.15, max=2.0)))
    fit = dict(function='gaussian_3d', q_max=0.15, cross_terms=['out_side'])
    cases = [('R2_side', 'R2_0', {}, 16.0), ('R2_out', 'R2_0', {}, 25.0),
             ('R2_side', 'R2_n', {}, 1.6 * res), ('R2_out', 'R2_n', {}, -2.5 * res),
             ('R2_out_side', 'R2_n', {}, 1.0 * res),
             ('R2_side', 'ratio', {'denominator': 'side', 'scale': 2.0}, 2 * 1.6 * res / 16.0),
             ('R2_out', 'ratio', {'denominator': 'out', 'scale': -2.0}, 2 * 2.5 * res / 25.0)]
    for vt, q, extra, want in cases:
        rec = record_femtoscopy(vt, kt_bins=((0.15, 0.60),), fit=fit, azimuthal=dict(base, quantity=q, **extra))
        v, e = evaluate(rec, qv=qv)
        ok = np.all(np.abs(v - want) < 4 * e + 0.02 * abs(want))
        check(f'{vt} {q} {extra or ""}', ok, f'{np.round(v, 3)} +- {np.round(e, 3)} (expected {want:.3f})')
    bins = [dict(min=a - np.pi / 8, max=a + np.pi / 8) for a in np.arange(4) * np.pi / 4]
    rec = record_femtoscopy('R2_side', kt_bins=((0.15, 0.60),), fit=fit,
                            azimuthal=dict(base, quantity='R2', angle_bins=bins))
    v, e = evaluate(rec, qv=qv)
    want = np.tile(16.0 + 2 * 1.6 * res * np.cos(2 * np.arange(4) * np.pi / 4), 2)
    check('R2_side at 0, 45, 90, 135 deg', np.all(np.abs(v - want) < 4 * e + 0.2), f'{np.round(v, 2)}')
    qv0, _ = _toy('flat')
    rec = record_femtoscopy('R2_side', kt_bins=((0.15, 0.60),), fit=fit, azimuthal=dict(base, quantity='R2_n'))
    v, e = evaluate(rec, qv=qv0)
    check('no plane dependence: R2_side,2 = 0', np.all(np.abs(v) < 4 * e + 0.05), f'{np.round(v, 3)} +- {np.round(e, 3)}')


def _analytic_container(levy=None):
    """A toy container whose sums are exactly pairs x (C - 1): a Gaussian
    of radius R(K_T) per model bin, or an isotropic Levy (R, alpha)."""
    cfg = toy_mc.ToyGenConfig(n_events=60, mult_mean=300, seed=9)
    ev, tr = toy_mc.generate_events(cfg)
    qv = toy_mc.make_qvector_data(ev, tr)
    qp = hbt.q_points()
    kt = np.array([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.75, 0.80, 1.00, 1.50, 2.00])
    K, F, E = len(kt) - 1, 12, qv.n_events
    rng = np.random.default_rng(2)
    N = rng.integers(20, 120, size=(E, 1, K, F)).astype(float)
    pairs = N * (N - 1)
    q = qp['q'] / hbt.HBARC
    Rk = 6.0 * (0.5 * (kt[1:] + kt[:-1]) / 0.2) ** -0.4
    num = np.zeros((E, 1, K, F, len(q)))
    for k in range(K):
        if levy is None:
            y = 0.8 * np.exp(-(Rk[k] ** 2 * q[:, 0] ** 2 + (0.9 * Rk[k]) ** 2 * q[:, 1] ** 2
                               + (1.2 * Rk[k]) ** 2 * q[:, 2] ** 2))
        else:
            y = levy[0] * np.exp(-np.abs(levy[1] * np.linalg.norm(q, axis=1)) ** levy[2])
        num[:, 0, k] = pairs[:, 0, k, :, None] * y[None, None, :]
    qv.hbt = hbt.HBTSums(num=num, pairs=pairs, N=N, species=[211], rows=[[1]], kt_edges=kt,
                         phi_edges=np.linspace(-np.pi, np.pi, F + 1), y_cut=1.0, **qp)
    return qv, Rk, kt


def test_bins_points_levy():
    qv, Rk, kt = _analytic_container()
    rec = record_femtoscopy('R_out', kt_bins=((0.20, 0.25), (0.15, 0.25), (0.52, 0.57)), cent_classes=('0-100%',))
    v, e = evaluate(rec, qv=qv)
    check('a model bin: its radius', abs(v[0] - Rk[1]) < 1e-4, f'{v[0]:.5f} vs {Rk[1]:.5f}')
    # the merged bin: the fit of the pair-weighted sum of its two bins
    w = qv.hbt.pairs[:, 0, :2].sum(axis=(0, 2))
    y = sum(w[k] * 0.8 * np.exp(-(Rk[k] ** 2 * (qv.hbt.q[:, 0] / hbt.HBARC) ** 2 + (0.9 * Rk[k]) ** 2
                                  * (qv.hbt.q[:, 1] / hbt.HBARC) ** 2 + (1.2 * Rk[k]) ** 2
                                  * (qv.hbt.q[:, 2] / hbt.HBARC) ** 2)) for k in range(2)) / w.sum()
    m = np.linalg.norm(qv.hbt.q, axis=1) <= 0.15
    p = hbt.fit_gaussian_3d(y[m], qv.hbt.q[m], qv.hbt.q_weight[m])
    check('a merged bin: the fit of its pair-weighted sum', abs(v[1] - np.sqrt(p[1])) < 1e-6,
          f'{v[1]:.5f} vs {np.sqrt(p[1]):.5f}')
    mt = lambda k: np.sqrt(k ** 2 + hbt.PION_MASS ** 2)  # noqa: E731
    want = np.interp(mt(0.545), [mt(0.525), mt(0.575)], [Rk[7], Rk[8]])
    check('a bin off the edges: linear in m_T between bin centres (no sum_pt: centres)',
          abs(v[2] - want) < 1e-4, f'{v[2]:.5f} vs {want:.5f}')
    rec = record_femtoscopy('R_out', kt_bins=((mt(0.2), mt(0.25)),), variable='mT', cent_classes=('0-100%',))
    v2, _ = evaluate(rec, qv=qv)
    check('an m_T bin on the edges is the K_T bin', abs(v2[0] - Rk[1]) < 1e-4, f'{v2[0]:.5f}')
    rec = record_femtoscopy('R_out', points=(0.3, 0.33), cent_classes=('0-100%',))
    v3, _ = evaluate(rec, qv=qv)
    want = np.interp(mt(0.33), [mt(0.325), mt(0.375)], [Rk[3], Rk[4]])
    check('points: interpolated', abs(v3[1] - want) < 1e-4, f'{v3[1]:.5f} vs {want:.5f}')
    qv, _, _ = _analytic_container(levy=(0.7, 7.0, 1.3))
    fit = dict(function='levy_1d', q_min=0.0, q_max=0.3)
    for vt, want in (('levy_R', 7.0), ('levy_alpha', 1.3)):
        v, e = evaluate(record_femtoscopy(vt, fit=fit, cent_classes=('0-100%',)), qv=qv)
        check(f'{vt}: the Levy parameter', np.all(np.abs(v / want - 1) < 1e-3), f'{np.round(v, 4)}')


def test_container():
    qv, _, _ = _analytic_container()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'c.npz')
        qv.save(path)
        from analysis.qvector import QVectorData
        back = QVectorData.load(path)
    check('save/load keeps the sums', back.hbt is not None and np.array_equal(back.hbt.num, qv.hbt.num)
          and np.array_equal(back.hbt.q_weight, qv.hbt.q_weight) and back.hbt.y_cut == qv.hbt.y_cut)
    bad = qv.hbt.to_arrays(prefix='')
    bad['pairs'] = bad['pairs'] + 3.0
    try:
        hbt.HBTSums(**bad)
        ok = False
    except ValueError:
        ok = True
    check('validation: pairs != N (N - 1) refused', ok)
    from analysis.sim_package import _build_2d
    arrays = dict(Qn=qv.Qn, pt_bin_edges=qv.pt_bin_edges, masses=qv.masses, species_names=qv.species_names,
                  nsamples=qv.nsamples, rap_max=qv.rap_max, hbt=qv.hbt.to_arrays(prefix=''))
    c = _build_2d(arrays, 'test')
    check('simulation package: the hbt field', c.hbt is not None and c.hbt.n_events == qv.n_events)


def test_refusals():
    for name, rec in (('lambda', record_femtoscopy('lambda')),
                      ('R_inv', record_femtoscopy('R_inv')),
                      ('pair rest frame', dict(record_femtoscopy('R_out'), frame='PRF')),
                      ('kaon pairs', dict(record_femtoscopy('R_out'), pair_type='K+K+')),
                      ('no q range', record_femtoscopy('R_out', fit=dict(function='gaussian_3d'))),
                      ('a Levy value from a Gaussian fit', record_femtoscopy('levy_R'))):
        try:
            resolve(rec)
            ok = False
        except ValueError:
            ok = True
        check(f'refused: {name}', ok)
    check('dispatched', resolve(record_femtoscopy('R_out'))['compute'] == 'femtoscopy')
    cfg = toy_mc.ToyGenConfig(n_events=30, mult_mean=100, seed=1)
    ev, tr = toy_mc.generate_events(cfg)
    try:
        evaluate(record_femtoscopy('R_out'), qv=toy_mc.make_qvector_data(ev, tr), with_jackknife=False)
        ok = False
    except ValueError:
        ok = True
    check('refused: a container without HBT sums', ok)


# ── 3D containers: sums in bins of the pions' rapidity ────────────────────

Y_EDGES = (-1.0, -0.5, 0.0, 0.5, 1.0)


def _toy3d(kind):
    key = ('3d', kind)
    if key in _CACHE:
        return _CACHE[key]
    flow = {2: dict(kind='const', value=0.15)}
    cfg = toy_mc.ToyGenConfig(n_events=300, mult_mean=2500, mult_sigma=600, flow=flow, seed=13)
    ev, tr = toy_mc.generate_events(cfg)
    grid = toy_mc.make_qgrid_data(ev, tr, n_eta=60, eta_half=3.0)
    if kind == 'tilt':
        def src(pt, d, y):
            c = np.zeros((len(pt), 3, 3))
            c[:, 0, 0], c[:, 1, 1] = 25.0, 16.0
            c[:, 2, 2] = np.where(np.abs(y) < 0.5, 36.0, 49.0)
            c[:, 0, 2] = c[:, 2, 0] = np.where(y >= 0.5, 6.0, np.where(y < -0.5, -6.0, 0.0))
            return c
    else:                                                   # 'az': the 2D azimuthal source, any y
        def src(pt, d, y):
            c = np.zeros((len(pt), 3, 3))
            c[:, 0, 0] = 25.0 + 2 * (-2.5) * np.cos(2 * d)
            c[:, 1, 1] = 16.0 + 2 * 1.6 * np.cos(2 * d)
            c[:, 2, 2] = 36.0
            c[:, 0, 1] = c[:, 1, 0] = 2 * 1.0 * np.sin(2 * d)
            return c
    grid.hbt = toy_mc.make_hbt_sums_3d(ev, tr, src, y_edges=Y_EDGES, seed=17)
    _CACHE[key] = (grid, tr)
    return grid, tr


def _rec3d(vt, window, **kw):
    rec = record_femtoscopy(vt, **kw)
    rec['kinematic_range'] = dict(y=dict(min=window[0], max=window[1]), pT=dict(min=0.15, max=1.0))
    rec['centrality'] = dict(rec['centrality'], eta=[dict(min=-1.0, max=1.0)])
    return rec


def test_3d_rapidity_windows():
    grid, _ = _toy3d('tilt')
    fit = dict(function='gaussian_3d', q_max=0.15, cross_terms=['out_long'])
    for window, Rl, ol in (((-0.5, 0.5), 6.0, 0.0), ((0.5, 1.0), 7.0, 6.0), ((-1.0, -0.5), 7.0, -6.0)):
        for vt, want in (('R_out', 5.0), ('R_side', 4.0), ('R_long', Rl)):
            v, e = evaluate(_rec3d(vt, window, fit=fit), grid=grid)
            check(f'3D {window}: {vt}', np.all(np.abs(v / want - 1) < 0.03) and np.all(e > 0),
                  f'{np.round(v, 3)} +- {np.round(e, 3)} (input {want})')
        v, e = evaluate(_rec3d('R2_out_long', window, fit=fit), grid=grid)
        check(f'3D {window}: R2_out_long', np.all(np.abs(v - ol) < 4 * e + 0.5),
              f'{np.round(v, 2)} +- {np.round(e, 2)} (input {ol})')
    hb = grid.hbt.window(0.0, 1.0)
    check('a window sums its bins', np.allclose(hb.num, grid.hbt.num[:, :, 2:4].sum(axis=2), rtol=1e-6)
          and np.array_equal(hb.pairs, grid.hbt.pairs[:, :, 2:4].sum(axis=2)))
    check('one copy per window', grid.hbt.window(0.0, 1.0) is hb)


def test_3d_azimuthal():
    grid, tr = _toy3d('az')
    plane = {'eta': (-1, 1), 'pT': (0.15, 2.0)}
    psiQ = np.angle(hbt._plane_vectors_3d(grid, 2, plane)) / 2
    res = float(np.mean(np.cos(2 * (psiQ - tr['psi'][2]))))
    base = dict(harmonic=2, plane=dict(eta=dict(min=-1, max=1), pT=dict(min=0.15, max=2.0)))
    fit = dict(function='gaussian_3d', q_max=0.15, cross_terms=['out_side'])
    for vt, q, want in (('R2_side', 'R2_0', 16.0), ('R2_side', 'R2_n', 1.6 * res), ('R2_out', 'R2_n', -2.5 * res),
                        ('R2_out_side', 'R2_n', 1.0 * res)):
        rec = _rec3d(vt, (-0.5, 0.5), kt_bins=((0.15, 0.60),), fit=fit, azimuthal=dict(base, quantity=q))
        v, e = evaluate(rec, grid=grid)
        check(f'3D azimuthal {vt} {q}', np.all(np.abs(v - want) < 4 * e + 0.02 * abs(want)),
              f'{np.round(v, 3)} +- {np.round(e, 3)} (expected {want:.3f}, resolution {res:.3f})')


def test_3d_container_and_refusals():
    grid, _ = _toy3d('tilt')
    fit = dict(function='gaussian_3d', q_max=0.15)
    for name, rec in (('an eta window on 3D', record_femtoscopy('R_out', fit=fit)),
                      ('a window off the y edges', _rec3d('R_out', (-0.3, 0.3), fit=fit))):
        try:
            evaluate(rec, grid=grid, with_jackknife=False)
            ok = False
        except ValueError:
            ok = True
        check(f'refused: {name}', ok)
    cfg = toy_mc.ToyGenConfig(n_events=30, mult_mean=100, seed=1)
    ev, tr = toy_mc.generate_events(cfg)
    bare = toy_mc.make_qgrid_data(ev, tr)
    for name, h in (('a 3D container without HBT sums', None),
                    ('sums that are not rapidity-binned', _analytic_container()[0].hbt)):
        bare.hbt = h
        try:
            evaluate(_rec3d('R_out', (-0.5, 0.5), fit=fit), grid=bare, with_jackknife=False)
            ok = False
        except ValueError:
            ok = True
        check(f'refused: {name}', ok)
    for vt, cross in (('R2_out_long', ['out_side']), ('R2_out_side', ['out_long'])):
        try:
            resolve(_rec3d(vt, (0.5, 1.0), fit=dict(fit, cross_terms=cross)))
            ok = False
        except ValueError:
            ok = True
        check(f'refused: {vt} without its cross term', ok)
    arrays = {k: getattr(grid.hbt, k) for k in hbt.HBTSums3D.FIELDS}
    bad = dict(arrays, pairs=arrays['pairs'] + 3.0)
    try:
        hbt.HBTSums3D(**bad)
        ok = False
    except ValueError:
        ok = True
    check('validation: pairs != N (N - 1) per y bin refused', ok)
    from analysis.sim_package import SimPackageError, build_container
    g = dict(Qn=grid.Qn, eta_edges=grid.eta_edges, pt_edges=grid.pt_edges, cent_mult=grid.cent_mult,
             nsamples=grid.nsamples, positives_only=True)
    c = build_container(dict(g, hbt=arrays), '3d')
    check('simulation package: a 3D grid with hbt', c.hbt is not None and c.hbt.n_events == grid.n_events)
    c = build_container({'species': {211: dict(g)}, 'combined': dict(g), 'hbt': arrays}, '3d')
    check('simulation package: a species collection with hbt', c.hbt is not None)
    try:
        build_container(dict(g, hbt=dict(arrays, y_cut=1.0)), '3d')
        ok = False
    except SimPackageError:
        ok = True
    check('simulation package: a 3D hbt with unknown fields refused', ok)


def test_3d_mean_pt():
    """<pT> per K_T bin of the pions in a rapidity window from a species
    collection's pion grid: exact on a y-binned grid (the adapters'
    layout); on an eta grid the cells are mapped to y by their centres."""
    from analysis.qvector import MultiSpeciesGrid
    from analysis.sim_package import _build_3d
    cfg = toy_mc.ToyGenConfig(n_events=40, mult_mean=1500, seed=21)
    ev, tr = toy_mc.generate_events(cfg)
    ipi = toy_mc.SPECIES_NAMES.index('pion')
    pions = [{k: (v[e['species_idx'] == ipi] if isinstance(v, np.ndarray) and len(v) == len(e['pt']) else v)
              for k, v in e.items()} for e in ev]
    comb = toy_mc.make_qgrid_data(ev, tr, n_eta=120, eta_half=3.0, n_pt=30)
    ge = toy_mc.make_qgrid_data(pions, tr, n_eta=120, eta_half=3.0, n_pt=30)
    as_y = [dict({k: v for k, v in e.items() if k != 'y'}, eta=e['y']) for e in pions]   # bins in y
    yg = toy_mc.make_qgrid_data(as_y, tr, n_eta=20, eta_half=1.0, n_pt=30)
    gy = _build_3d(dict(Qn=yg.Qn, y_edges=yg.eta_edges, pt_edges=yg.pt_edges, cent_mult=yg.cent_mult,
                        nsamples=yg.nsamples, positives_only=True, sum_pt=yg.sum_pt), 'test', pdg=211)
    kt = ge.pt_edges[1:8:2]
    want = np.array([[np.mean(e['pt'][(np.abs(e['y']) < 0.5) & (e['pt'] >= a) & (e['pt'] < b)])
                      for a, b in zip(kt[:-1], kt[1:])] for e in pions])
    mpt = hbt._mean_pt_per_bin_3d(MultiSpeciesGrid({211: gy}, combined=comb), (211,), kt, (-0.5, 0.5))
    check('3D <pT> per K_T bin in a y window, y-binned pion grid', np.allclose(mpt, want, rtol=1e-9),
          f'max rel diff {np.max(np.abs(mpt / want - 1)):.2e}')
    r = hbt._mean_pt_per_bin_3d(MultiSpeciesGrid({211: ge}, combined=comb), (211,), kt, (-0.5, 0.5)) / want - 1
    check('3D <pT>, eta-binned pion grid (cells mapped by their centres)', np.max(np.abs(r.mean(axis=0))) < 0.01,
          f'mean over events {np.round(r.mean(axis=0), 4)}')
    check('3D <pT>: None without pion grids', hbt._mean_pt_per_bin_3d(ge, (211,), kt, (-0.5, 0.5)) is None)

if __name__ == '__main__':
    tests = [test_gaussian_source, test_azimuthal, test_bins_points_levy, test_container, test_refusals,
             test_3d_rapidity_windows, test_3d_azimuthal, test_3d_mean_pt, test_3d_container_and_refusals]
    n_pass = 0
    for t in tests:
        try:
            t()
            n_pass += 1
        except AssertionError as exc:
            print(f'FAILED {t.__name__}: {exc}')
    print(f'{n_pass}/{len(tests)} passed')
    sys.exit(0 if n_pass == len(tests) else 1)
