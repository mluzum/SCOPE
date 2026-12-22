"""Scalar-product v_n in bins that many events leave empty.

v_n{SP} averages (Q_poi/n_poi).Q_ref* over events.  An event without a
particle of interest (POI) has no such value; until December 2026 it counted
as 0, so v_n came out multiplied by the share of events with a particle, and
v_n(pT) turned over where the particles ran out.  Both averages, the
numerator and the reference power, run over the events with a POI.  Checks:
  - core: equal to the explicit sum over those events for random flow vectors
    and weights, one reference or one per bin; unchanged (the plain average)
    when every event has a POI;
  - a wide class (multiplicity 100-1000, POI proportional to it): v2 does not
    depend on how sparse the bin is, from 0.3 to 20 POI per event;
  - a bin whose only POI are in events of negligible weight (the tail of the
    class's Poisson edges), one without POI, a class below two events: NaN;
  - production path, 2D: v2(pT) of protons that most events lack in a bin, or
    all have, recovers the injected 0.12, whatever nsamples (3D species grids:
    test_toy_mc_sp_poi.py, equal to the particle level with empty events);
  - a bin whose particles are all in one event: undefined (the jackknife
    replicate without the event is, so the error came out ~1e-9), in the toy
    harness and in run_pipeline, which counts such replicates (jk_undefined);
  - rapidity-odd v1: the core equals the explicit sum over the events with a
    POI, and v1 of a sparse species equals that of a dense one.
Run: python3 tests/test_toy_mc_sp_sparse.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
os.chdir(ROOT)

from analysis.observables_2d import _core_vn2_sp_diff, _sp_harmonic1, compute_v1_odd_sp_diff_eta  # noqa: E402
from analysis.toy_mc import ToyGenConfig, evaluate, generate_events, make_qvector_data  # noqa: E402

results = []
G = np.linspace(0, 2 * np.pi, 20001)


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}")


def flow_vector(rng, counts, v, psi, n=2):
    """Sum of e^{in phi} over counts particles per event, dN/dphi ~ 1 + 2 v cos n(phi - psi)."""
    cdf = (G + 2 * v * np.sin(n * G) / n) / (2 * np.pi)
    e = np.repeat(np.arange(len(counts)), counts)
    phi = np.interp(rng.random(len(e)), cdf, G)
    z = np.exp(1j * n * (phi + psi[e]))
    return np.bincount(e, z.real, len(counts)) + 1j * np.bincount(e, z.imag, len(counts))


def explicit(q, n, qr, nr, dq, w):
    """One bin, one harmonic: the averages over the events with n > 0, spelled out."""
    s = [i for i in range(len(n)) if n[i] > 0]
    num = sum(w[i] * ((q[i] * np.conj(qr[i])).real - dq[i]) / n[i] for i in s) / sum(w[i] for i in s)
    p = sum(w[i] * (abs(qr[i]) ** 2 - nr[i]) for i in s) / sum(w[i] for i in s)
    return num / (np.sign(p) * np.sqrt(abs(p)))


def test_core():
    rng = np.random.default_rng(4)
    ne, nh, nb = 60, 4, 5
    z = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)          # noqa: E731
    w = rng.uniform(0.2, 2.0, ne)
    n = rng.poisson([0.4, 1.0, 3.0, 9.0, 50.0], (ne, nb)) * rng.uniform(0.5, 1.0, (ne, nb))
    n[:, 4] = np.maximum(n[:, 4], 0.5)
    q = z(ne, nh, nb) * np.sqrt(n)[:, None, :]
    dq = 0.3 * n
    for name, qr, nr in (('one reference', 9 * z(ne, nh), rng.uniform(50, 90, ne)),
                         ('one per bin', 9 * z(ne, nh, nb), rng.uniform(50, 90, (ne, nb)))):
        got = _core_vn2_sp_diff(q, n, qr, w, dQ_cross=dq, n_ref=nr).reshape(nh - 1, nb)
        r = qr if qr.ndim == 3 else np.repeat(qr[:, :, None], nb, axis=2)
        m = nr if nr.ndim == 2 else np.repeat(nr[:, None], nb, axis=1)
        want = np.array([[explicit(q[:, h, b], n[:, b], r[:, h, b], m[:, b], dq[:, b], w) for b in range(nb)]
                         for h in range(1, nh)])
        check(f'core, {name}: the explicit sums over the events with a POI', np.allclose(got, want, rtol=1e-11))
    r2 = np.average((q[:, 2, 4] * np.conj(qr[:, 2, 4])).real / n[:, 4] - 0.3, weights=w)
    p2 = np.average(np.abs(qr[:, 2, 4]) ** 2 - nr[:, 4], weights=w)
    check('core: the plain event average where every event has a POI',
          np.isclose(got[1, 4], r2 / (np.sign(p2) * np.sqrt(abs(p2))), rtol=1e-11))


def test_wide_class():
    rng = np.random.default_rng(8)
    ne = 60000
    M, psi = rng.integers(100, 1000, ne), rng.uniform(0, 2 * np.pi, ne)
    qr = flow_vector(rng, M, 0.06, psi)
    lam = (0.3, 1.0, 3.0, 20.0)
    n = np.stack([rng.poisson(x * M / M.mean()) for x in lam], axis=1)
    q = np.stack([flow_vector(rng, n[:, b], 0.10, psi) for b in range(len(lam))], axis=1)
    def v2(sel):
        return _core_vn2_sp_diff(np.stack([n + 0j, q], axis=1)[sel], n[sel].astype(float),
                                 np.stack([M + 0j, qr], axis=1)[sel], np.ones(len(M[sel])), n_ref=M[sel].astype(float))
    v = v2(np.arange(ne))
    jk = np.array([v2(np.arange(ne) % 20 != k) for k in range(20)])
    e = np.sqrt(19 / 20 * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    share = (n > 0).mean(axis=0)
    dense = 0.10 * M.mean() / np.sqrt((M.astype(float) ** 2).mean())           # <v M> / sqrt<M^2>: not normalized by M
    check('wide class: v2 of the dense limit however sparse the bin',
          np.all(np.abs(v - dense) < 3 * e + 0.03 * dense) and share[0] < 0.3,
          f'v2 {np.round(v, 4)} +- {np.round(e, 4)}, dense {dense:.4f}, events with a POI {np.round(share, 2)}')
    old = v[0] * share[0]
    check('the events without a POI counted as 0 would give', old < 0.4 * dense, f'{old:.4f}')


def test_undefined():
    rng = np.random.default_rng(3)
    ne = 40
    psi = rng.uniform(0, 2 * np.pi, ne)
    M = np.full(ne, 300)
    qr = flow_vector(rng, M, 0.1, psi)
    n = np.zeros((ne, 3))
    n[:, 0] = 5
    n[3, 1] = 2                       # one event only
    q = np.stack([flow_vector(rng, n[:, b].astype(int), 0.1, psi) for b in range(3)], axis=1)
    w = np.ones(ne)
    args = (np.stack([n + 0j, q], axis=1), n, np.stack([M + 0j, qr], axis=1))
    v = _core_vn2_sp_diff(*args, w, n_ref=M.astype(float))
    w[3] = 1e-60
    t = _core_vn2_sp_diff(*args, w, n_ref=M.astype(float))
    check('no POI: NaN; POI only in an event of weight 1e-60: NaN; the other bin defined',
          np.isfinite(v[:2]).all() and np.isnan(v[2]) and np.isfinite(t[0]) and np.isnan(t[1:]).all(), f'{v} {t}')
    check('a class below two events: NaN, not 0', np.isnan(_core_vn2_sp_diff(*args, w * 0.01)).all())


def _events(keep, seed=21, ne=6000):
    """Pions (v2 = 0.05) and protons (v2 = 0.12, a random share `keep` of
    them) on one event plane."""
    def cfg(species, mult, v, sd):
        return ToyGenConfig(n_events=ne, mult_mean=mult, mult_sigma=0.05 * mult, rap_max=1.0, seed=sd,
                            species_mix={species: 1.0}, flow={2: dict(kind='const', value=v)})
    A, ta = generate_events(cfg('pion', 700, 0.05, seed))
    B, tb = generate_events(cfg('proton', 12, 0.12, seed + 1))
    rng = np.random.default_rng(seed + 2)
    out = []
    for e in range(ne):
        on = rng.random(len(B[e]['pt'])) < keep
        b = {k: x[on] for k, x in B[e].items()}
        b['species_idx'] = np.full(on.sum(), 2)                    # the toy containers' proton slot
        b['phi'] = (b['phi'] + ta['psi'][2][e] - tb['psi'][2][e]) % (2 * np.pi)
        out.append({k: np.concatenate([A[e][k], b[k]]) for k in A[e]})
    return out, ta


def _record(bins):
    return dict(observable_type='flow_vn', method='scalar_product', dimensionality='differential_pT', harmonic=2,
                value_type='v2', hepdata_file='t.yaml', inspire_id='0', version=1,
                kinematic_range={'eta': {'min': -0.8, 'max': 0.8},
                                 'pT': {'min': bins[0], 'max': bins[-1], 'bins': bins}},
                flow_reference={'eta': [{'min': -0.8, 'max': 0.8}], 'pT': {'min': 0.2, 'max': 2.0}},
                centrality={'classes': ['0-100%'], 'eta': [{'min': -0.5, 'max': 0.5}]},
                particle_id={'species': 'p + pbar'})


def test_production():
    bins = [0.4, 0.8, 1.2, 2.0]
    for name, keep in (('sparse', 0.08), ('dense', 1.0)):
        ev, tr = _events(keep)
        n = np.array([[((e['species_idx'] == 2) & (e['pt'] > lo) & (e['pt'] < hi)).sum()
                       for lo, hi in zip(bins[:-1], bins[1:])] for e in ev])
        qv = make_qvector_data(ev, tr, n_pt=30, n_harm=4)
        v, e = evaluate(_record(bins), qv=qv, cent_method='simple')
        share = (n > 0).mean(axis=0)
        check(f'2D, {name} protons: the injected 0.12', np.all(np.abs(v - 0.12) < 3.5 * e) and np.all(e < 0.025)
              and (name == 'dense' or np.all(share < 0.45)),
              f'{np.round(v, 4)} +- {np.round(e, 4)}, events with one {np.round(share, 2)}')
        if name == 'sparse':
            check('2D, sparse: counting the other events as 0 is excluded', np.sum(((v * share - 0.12) / e) ** 2) > 30)
        # 50 particlizations stored as one event: the same estimator, weights 1/50
        qs = make_qvector_data(ev, tr, n_pt=30, n_harm=4)
        qs.nsamples = np.full(qs.n_events, 50.0)
        vs, _ = evaluate(_record(bins), qv=qs, cent_method='simple', with_jackknife=False)
        check(f'2D, {name}: the estimator does not depend on nsamples', np.allclose(vs, v, rtol=1e-10))


def test_one_event():
    """A bin whose particles are all in one event: the jackknife has no error
    for it (the replicate without the event is undefined)."""
    import h5py
    import test_sim_package as tsp
    from analysis.dispatcher import resolve
    from test_ratios import find
    ev, tr = _events(1.0, ne=400)
    qv = make_qvector_data(ev, tr, n_pt=30, n_harm=4)
    lo, hi = np.searchsorted(qv.pt_centers, [0.8, 1.2])
    qv.Qn[np.arange(400) != 7, 2, :, lo:hi] = 0.0
    v, e = evaluate(_record([0.4, 0.8, 1.2, 2.0]), qv=qv, cent_method='simple')
    check('toy harness: undefined, the other bins defined', np.isnan(v[1]) and np.isnan(e[1])
          and np.isfinite(v[[0, 2]]).all() and np.all(e[[0, 2]] > 0), f'{v} {e}')
    with tempfile.TemporaryDirectory() as tmp:
        pkg, data, *_ = tsp._package(tmp, 'toy_adapter_lone')
        qn, ns = tsp._jetscape_qns(n_ev=600, seed=9)
        cell = int(np.searchsorted(tsp.PTCUTS, 1.0, side='right'))
        qn[np.arange(600) != 11, 1, :, cell] = 0.0                  # kaons of this cell: event 11 only
        qn[11, 1, :, cell] = 3.0
        np.save(Path(data) / 'Qns_0.npy', qn)
        np.save(Path(data) / 'Nsamples_0.npy', ns)
        edges = [float(x) for x in tsp.PTCUTS[cell - 1:cell + 3]]
        src = find('data/flow_vn', lambda d: str((d.get('collision_system') or {}).get('reaction')).startswith('AU AU')
                   and abs(float((d.get('collision_system') or {}).get('energy_gev') or 0) - 200) < 1
                   and resolve(d)['compute'] == 'vn2_sp_diff_pT')
        r = {k: x for k, x in src[2].items() if k not in ('table_rows', 'notes', 'eta_gap', 'subevents', 'particles')}
        r.update(harmonic=2, particle_id={'species': 'K+ + K-'},
                 centrality={'classes': ['0-100%'], 'eta': [{'min': -3.9, 'max': -3.0}, {'min': 3.0, 'max': 3.9}]},
                 flow_reference={'eta': [{'min': -1.0, 'max': 1.0}], 'pT': {'min': 0.2, 'max': 2.0}},
                 kinematic_range={'eta': {'min': -1.0, 'max': 1.0}, 'pT': {'min': edges[0], 'max': edges[-1], 'bins': edges}})
        yaml.safe_dump(r, open(os.path.join(tmp, 'r.yaml'), 'w'))
        yaml.safe_dump({'records': [{'fpath': os.path.join(tmp, 'r.yaml'), 'doc_index': 0}]},
                       open(os.path.join(tmp, 'm.yaml'), 'w'))
        out = os.path.join(tmp, 'o.h5')
        p = subprocess.run([sys.executable, 'scripts/run_pipeline.py', '--manifest', os.path.join(tmp, 'm.yaml'),
                            '--sim-package', str(pkg), '--design-point', '0', '--variant', 'plain', '--output', out],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode or 'Skipping' in p.stdout or 'skip' in p.stdout:
            print(p.stdout[-1500:], p.stderr[-1500:])
        with h5py.File(out, 'r') as f:
            g = next(iter(f.values()))
            x = {k: g[k][()] for k in ('values', 'errors', 'covariance', 'jk_undefined')}
        check('run_pipeline: undefined (value, error, covariance), counted in jk_undefined; the other bins defined',
              list(x['jk_undefined']) == [0, 1, 0] and np.isnan(x['values'][1]) and np.isnan(x['errors'][1])
              and np.isnan(x['covariance'][1]).all() and np.isfinite(x['values'][[0, 2]]).all()
              and np.isfinite(x['covariance'][0, 2]), f'{x}')


def test_v1_odd():
    rng = np.random.default_rng(12)
    ne = 60000
    psi = rng.uniform(0, 2 * np.pi, ne)
    M = rng.integers(200, 400, ne)
    qc = flow_vector(rng, M, 0.08, psi, n=1)
    n = np.stack([rng.poisson(x, ne) for x in (0.3, 0.3, 15.0)], axis=1)
    v1 = (-0.05, 0.05, 0.05)
    q = np.stack([flow_vector(rng, n[:, b], abs(v1[b]), psi + (np.pi if v1[b] < 0 else 0), n=1) for b in range(3)], axis=1)
    one = np.ones(ne)
    d = {'q_poi': q, 'n_poi': n.astype(float), 'q_ref': np.repeat(qc[:, None], 3, axis=1),
         'n_ref': np.repeat(M[:, None], 3, axis=1).astype(float), 'dq': np.zeros((ne, 3)),
         'align_shared': np.repeat(M[:, None], 3, axis=1).astype(float), 'q_c': qc, 'n_c': M.astype(float),
         'q_sw': q[:, 2], 'n_sw': n[:, 2].astype(float), 'dq_sw': np.zeros(ne), 'sign': 1.0}
    v = compute_v1_odd_sp_diff_eta(d, one)
    check('odd v1 of sparse bins (0.3 particles per event) = the injected -0.05, 0.05, as the dense one',
          np.all(np.abs(v - np.array(v1)) < (0.012, 0.012, 0.003)), f'{np.round(v, 4)}')
    w = rng.uniform(0.1, 1.0, 50)
    s = slice(0, 50)
    got = _sp_harmonic1(q[s], n[s].astype(float), d['q_ref'][s], d['n_ref'][s], 0.2 * n[s], w)
    want = [explicit(q[s][:, b], n[s][:, b], qc[s], M[s], 0.2 * n[s][:, b], w) for b in range(3)]
    check('its core: the explicit sums over the events with a POI', np.allclose(got, want, rtol=1e-11))


if __name__ == '__main__':
    for t in (test_core, test_wide_class, test_undefined, test_production, test_one_event, test_v1_odd):
        print(t.__name__)
        t()
    print(f'\n{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
