"""The pipeline's fast sums against the formulas they replace.

  - observables_2d._make_jacobian_list: the closed form of the eta-window
    Jacobian against scipy quad of dy/deta (the implementation until
    December 2026), for every mass of the standard axis, windows on either
    side of and across mid-rapidity, and pT from 10 MeV to 10 GeV;
  - correlators.cell_sum and flow_vector_sum against the full einsum: whole
    grids, single pT cells, scattered species, empty windows, complex64
    input (accumulated in double precision), views without a contiguous
    last axis and one or two cell axes;
  - correlators.Container2D: the sums over the reference alone taken once
    for the pT bins of a record (ref_cache) equal each bin's own;
  - _window_qn, _compute_dq0_cross_species against cut_qvectors;
  - the per-class cores (vn2_gap, vn2_gap_poi, vn2_sp, vn2_sp_diff with one
    reference and one per bin) against per-harmonic np.average;
  - run_block_jackknife(covariance=False): the same values and errors, no
    covariance.
Run: python3 tests/test_fast_sums.py
"""
import os
import sys

import numpy as np
from scipy import integrate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from analysis import observables_2d as o  # noqa: E402
from analysis import pipeline_dispatch as pd  # noqa: E402
from analysis.correlators import Container2D, cell_sum, correlator_arrays, flow_vector_sum  # noqa: E402

results = []


def check(name, ok):
    results.append((name, bool(ok)))
    print(('  PASS ' if ok else '  FAIL ') + name)


def close(a, b, tol=1e-12):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and \
        np.allclose(a, b, rtol=tol, atol=tol * max(np.nanmax(np.abs(b)), 1e-300), equal_nan=True)


class QV:
    """The attributes of a 2D container the sums read."""
    rap_max = 3.25

    def __init__(self, n=120, S=5, H=6, P=12, seed=1):
        rng = np.random.default_rng(seed)
        self.pt_bin_edges = np.linspace(0.0, 3.0, P + 1)
        self.pt_centers = 0.5 * (self.pt_bin_edges[1:] + self.pt_bin_edges[:-1])
        self.masses = np.array([0.138, 0.138, 0.494, 0.938, 1.19])[:S]
        self.nsamples = rng.integers(5, 40, n)
        N = rng.poisson(30.0, (n, S, P)).astype(float)
        self.Qn = N[:, :, None, :] * rng.uniform(0, 0.4, (n, S, H, P)) * np.exp(
            2j * np.pi * rng.uniform(size=(n, S, H, P)))
        self.Qn[:, :, 0, :] = N
        self.n_events = n


def test_jacobian():
    pt = np.array([0.01, 0.1, 0.35, 1.0, 3.0, 10.0])
    m = np.array([0.13957, 0.49368, 0.93827, 1.115683, 1.1894, 1.32171, 1.67245])
    worst = 0.0
    for lo, hi in ((-0.8, 0.8), (2.8, 5.1), (-3.7, -1.7), (0.4, 0.8), (-1.0, 2.5)):
        quad = np.array([[integrate.quad(lambda e: p * np.cosh(e) / np.sqrt(mm ** 2 + p ** 2 * np.cosh(e) ** 2),
                                         lo, hi, limit=200)[0] for p in pt] for mm in m])
        worst = max(worst, np.max(np.abs(o._make_jacobian_list(pt, m, lo, hi) / quad - 1)))
    check(f'closed-form eta window = the integral of dy/deta (largest difference {worst:.1e})', worst < 1e-10)


def test_cell_sums():
    qv = QV()
    rng = np.random.default_rng(2)
    full = rng.uniform(0.1, 1, qv.Qn.shape[1::2])
    one, scattered, empty = np.zeros_like(full), np.zeros_like(full), np.zeros_like(full)
    one[:, 4] = full[:, 4]
    scattered[[0, 3], 2:7] = full[[0, 3], 2:7]
    x = qv.Qn[:, :, 2, :]
    ok = all(close(cell_sum(x, a), np.einsum('esp,sp->e', x, a)) for a in (full, one, scattered))
    check('cell_sum = einsum (whole grid, one pT cell, scattered species)', ok)
    check('no cell with weight: zero', np.all(cell_sum(x, empty) == 0) and np.all(flow_vector_sum(qv.Qn, empty) == 0))
    y = qv.Qn[:, :, 0, :].real                       # strides of two doubles
    check('a view without a contiguous last axis', close(cell_sum(y, scattered), np.einsum('esp,sp->e', y, scattered)))
    z = np.moveaxis(qv.Qn, 2, -1)[..., 3]
    check('a moved axis', close(cell_sum(z, scattered), np.einsum('esp,sp->e', z, scattered)))
    f = x[:, 1, :]
    check('one cell axis, weights broadcast', close(cell_sum(f, full[1]), f @ full[1])
          and close(cell_sum(x, full[:1]), np.einsum('esp,p->e', x, full[0])))
    c = x.astype(np.complex64)
    check('complex64 cells: accumulated in double precision',
          cell_sum(c, full).dtype == np.complex128 and close(cell_sum(c, full), np.einsum(
              'esp,sp->e', c.astype(complex), full)))
    check('flow_vector_sum = einsum over every harmonic', all(
        close(flow_vector_sum(qv.Qn, a), np.einsum('eshp,sp->eh', qv.Qn, a)) for a in (full, one, scattered)))


def test_windows():
    qv = QV()
    A, B = o.cut_qvectors(qv, -0.8, 0.3), o.cut_qvectors(qv, 1.2, 2.4)
    idx, lo, hi = [0, 2, 3], 2, 9
    ok = all(close(pd._window_qn(qv, jac, idx, 2.0, lo, hi), 2.0 * cut[:, idx, :, lo:hi].sum(axis=(1, 3)))
             for cut, jac in (A, B))
    check('window flow vectors = cut_qvectors summed over species and pT', ok)
    w = [j[None] / (2 * qv.rap_max * qv.nsamples[:, None, None]) for j in (A[1], B[1])]
    ref = 4.0 * (qv.Qn[:, :, 0, :].real * w[0] * w[1])[:, idx, lo:hi].sum(axis=(1, 2))
    check('self-pair sums of w_A w_B', close(pd._compute_dq0_cross_species(qv, A[1], B[1], idx, 2.0, lo, hi), ref))
    check('... of w^2, every species', close(pd._compute_dq0_species(qv, A[1], None, 1.0, 0, 12),
                                             (qv.Qn[:, :, 0, :].real * w[0] ** 2).sum(axis=(1, 2))))
    s = lambda i, a, b: {'idx': i, 'pt': (a, b), 'jac': A[1]}      # noqa: E731
    ref_s, cache = s([0, 1, 2, 3], 1, 11), {}
    ok = True
    for poi in (s([3], 2, 4), s([3], 4, 8), s([0, 4], 0, 3)):
        shared = correlator_arrays(Container2D(qv, poi, ref_s, cache), 6, 4)
        own = correlator_arrays(Container2D(qv, poi, ref_s), 6, 4)
        ok &= set(shared) == set(own) and all(np.array_equal(shared[k], own[k]) for k in own)
    check('pT bins sharing the reference sums = each on its own', ok and cache and all(k[1] == 0 for k in cache))


def test_cores():
    rng = np.random.default_rng(4)
    n, H, B = 300, 6, 4
    z = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)      # noqa: E731
    w = rng.uniform(0, 1, n)
    flow = 0.4 * z(1, H) + 0.0
    qA, qB, pA, pB = (30 * (flow + 0.1 * z(n, H)) for _ in range(4))
    for q in (qA, qB, pA, pB):
        q[:, 0] = rng.uniform(50, 90, n)
    d1, d2 = rng.uniform(0, 5, n), rng.uniform(0, 5, n)
    avg = lambda x: np.average(x, axis=0, weights=w)                  # noqa: E731
    root = lambda x: np.sign(x) * np.sqrt(np.abs(x))                  # noqa: E731
    re = lambda a, b: np.real(a * np.conj(b))                         # noqa: E731
    M = [x[:, 0].real for x in (pA, pB, qA, qB)]
    gap = [root(avg(re(qA[:, h], qB[:, h]) - d1) / avg(M[2] * M[3] - d1)) for h in range(1, H)]
    check('vn2_gap', close(o.compute_vn2_subevent_per_cent(qA, qB, d1, w), gap))
    poi = [avg(re(pA[:, h], qB[:, h]) + re(pB[:, h], qA[:, h]) - 2 * d2) / avg(M[0] * M[3] + M[1] * M[2] - 2 * d2)
           / root(avg(re(qA[:, h], qB[:, h]) - d1) / avg(M[2] * M[3] - d1)) for h in range(1, H)]
    check('vn2_gap_poi', close(o.compute_vn2_gap_poi(pA, pB, qA, qB, d2, d1, w), poi))
    check('vn2_gap_poi without POI pairs: NaN',
          np.all(np.isnan(o.compute_vn2_gap_poi(0 * pA, 0 * pB, qA, qB, 0 * d2, d1, w))))
    ref_pow = avg(np.abs(qB) ** 2) - avg(d2)
    sp = [(avg(re(pA[:, h], qB[:, h])) - avg(d1)) / (root(ref_pow[h]) * avg(M[0])) for h in range(1, H)]
    check('vn2_sp', close(o.compute_vn2_sp(pA, qB, M[0], M[3], w, dQ_cross=d1, dQ0_ref=d2), sp))
    qp, npoi = 5 * (flow[:, :, None] + 0.2 * z(n, H, B)), rng.uniform(3, 9, (n, B))
    npoi[:, 2] = 0.0                                     # a bin without particles
    qp[:, :, 2] = 0.0
    for name, qr in (('one reference', qB), ('a reference per bin', 30 * (flow[:, :, None] + 0.1 * z(n, H, B)))):
        r = qr if qr.ndim == 3 else qr[:, :, None]
        want = np.full((H - 1, B), np.nan)
        for h in range(1, H):
            for b in (0, 1, 3):
                rb = r[:, h, b if qr.ndim == 3 else 0]
                want[h - 1, b] = avg(re(qp[:, h, b] / npoi[:, b], rb)) / np.sqrt(avg(np.abs(rb) ** 2))
        check(f'vn2_sp_diff, {name}, an empty bin NaN', close(o._core_vn2_sp_diff(qp, npoi, qr, w), want.ravel()))


def test_jackknife_without_covariance():
    from run_pipeline import run_block_jackknife
    from analysis.jackknife import covariance_from_replicates
    x = np.random.default_rng(3).normal(size=(200, 7)) + np.arange(7)
    f = lambda m: x[m].mean(axis=0) ** 2                              # noqa: E731
    v, e, c = run_block_jackknife(f, 200, 10)
    v2, e2, c2 = run_block_jackknife(f, 200, 10, covariance=False)
    check('same values and errors, no covariance', np.array_equal(v, v2) and np.array_equal(e, e2) and c2 is None)
    check('errors = the root of the covariance diagonal', close(e, np.sqrt(np.diag(c))))
    check('covariance from the replicates', close(covariance_from_replicates(run_block_jackknife.last[1]), c))


if __name__ == '__main__':
    for t in (test_jacobian, test_cell_sums, test_windows, test_cores, test_jackknife_without_covariance):
        print(t.__name__)
        t()
    failed = [n for n, ok in results if not ok]
    print(f'\n{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        raise SystemExit('FAILED: ' + ', '.join(failed))
