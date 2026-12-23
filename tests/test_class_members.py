"""Points that only events outside their centrality class define (analysis.class_members).

Poisson class weights reach 1e-10 or 1e-250 for events far from the class.  A
ratio of sums over particles is then defined, by those events alone, in bins
that no event of the class fills.  Checks:
  - members: the events with a tenth of the class's largest probability, the
    others 0, the sum kept; importance weights do not enter the choice; each
    cell of a combined class has its own largest probability;
  - class_average: an event without a tuple adds nothing to the numerator (its
    single-precision residue over the pairs of an event of weight 1e-22 gave
    1e9), equal to the explicit sums with and without harmonic axes;
  - class_values: undefined points NaN, the values of the others unchanged;
    full_sample_values asks for the check in the replicates whenever a
    replicate loses a point (random sparse samples, block by block);
  - every kind of pT-differential estimator on a toy whose high-pT particles
    are in central events only: undefined there in the peripheral class, where
    it had a value from the central events, and unchanged elsewhere;
  - <pT>, yields, E_T of a class without events: NaN, not 0;
  - run_pipeline: the same points undefined, and a point that one block holds
    up counted in jk_undefined.
Run: python3 tests/test_class_members.py
"""
import contextlib
import io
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

import analysis.class_members as cm  # noqa: E402
from analysis.correlators import class_average  # noqa: E402
from analysis.dispatcher import resolve  # noqa: E402
from analysis.jackknife import jackknife_blocks  # noqa: E402
from analysis.observables_2d import compute_dET_deta, compute_mean_pt, compute_yield_dNch_deta  # noqa: E402
from analysis.toy_mc import (  # noqa: E402
    ToyGenConfig, evaluate, generate_events, make_qvector_data, record_flow_diff_pt)

results = []


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}")


def test_members():
    raw = np.array([1.0, 0.9, 0.5, 0.11, 0.09, 1e-22, 0.0])
    ew = np.array([1.0, 1000.0, 1.0, 1000.0, 1000.0, 1e6, 1.0])
    m = cm.members(raw * ew, raw)
    check('members: probability at least a tenth of the largest, whatever the importance weights',
          list(m > 0) == [True] * 4 + [False] * 3 and np.allclose(m[:4] / (raw * ew)[:4], m[0] / ew[0]))
    check('members: the total is not lower', m.sum() >= (raw * ew).sum() and (m / ew).sum() >= raw.sum() * (1 - 1e-12))
    W = np.stack([raw, raw[::-1] * 1e-3], axis=1)
    check('members: each cell by its own largest probability',
          np.array_equal(cm.members(W, W) > 0, np.stack([m > 0, (m > 0)[::-1]], axis=1)))
    check('members: a class without events', np.array_equal(cm.members(np.zeros(3), np.zeros(3)), np.zeros(3)))


def test_class_average():
    rng = np.random.default_rng(1)
    ne, nh, nb = 50, 3, 4
    D = rng.uniform(1, 5, (ne, nb)) * (rng.random((ne, nb)) < 0.4)
    N = rng.normal(size=(ne, nh, nb)) * D[:, None]
    w = rng.uniform(0.1, 2, ne)
    dirty = N + 1e-13 * rng.normal(size=N.shape) * (D[:, None] == 0)
    want = np.einsum('e,ehb->hb', w, N) / (w @ D)
    check('class_average: the explicit sums (harmonic axis between event and bin)',
          np.array_equal(class_average(dirty, D, w), class_average(N, D, w)) and np.allclose(class_average(N, D, w), want))
    check('class_average: one count per event', np.allclose(class_average(N[:, :, 0], D[:, 0], w), want[:, 0])
          and np.allclose(class_average(N[:, 1, 0], D[:, 0], w), want[1, 0]))
    D1, N1 = np.zeros(ne), np.full(ne, 7e-13)                         # the residue of one particle's |Q|^2
    D1[3], N1[3] = 1e-3, 2e-4
    w[3] = 4.7e-22
    check('class_average: events without a pair do not add to the pair of an event of weight 1e-22',
          np.isclose(class_average(N1, D1, w), 0.2) and abs(w @ N1 / (w @ D1)) > 1e8,
          f'{float(class_average(N1, D1, w)):.3f}, with them {w @ N1 / (w @ D1):.2g}')
    check('class_average: no tuples, NaN', np.isnan(class_average(N1, np.zeros(ne), w)))


def test_replicates():
    rng = np.random.default_rng(6)
    ne, nb, worst, asked = 200, 6, 0, 0
    for t in range(200):
        share = rng.choice([0.004, 0.02, 0.3], nb)
        D = (rng.random((ne, nb)) < share) * rng.uniform(0.5, 2, (ne, nb))
        data = {'N': D * rng.normal(size=(ne, nb)), 'D': D}
        raw = np.where(rng.random(ne) < 0.6, rng.uniform(0.3, 1, ne), 10.0 ** rng.uniform(-200, -3, ne))
        w = raw * rng.choice([1.0, 300.0], ne)

        def core(d, w):
            return class_average(d['N'], d['D'], w)
        kept = jackknife_blocks(ne, 20)
        half = np.any([~k for k in kept[:10]], axis=0)
        v, need = cm.full_sample_values(core, data, w, raw, half)
        inside = raw >= 0.1 * raw.max()
        if not np.array_equal(np.isfinite(v), (D[inside] > 0).any(axis=0)) or not np.allclose(
                v[np.isfinite(v)], core(data, w)[np.isfinite(v)], rtol=1e-15) or not np.array_equal(
                v, cm.class_values(core, data, w, raw), equal_nan=True):
            worst += 1
        asked += need
        for k in kept:
            r = cm.class_values(core, {x: a[k] for x, a in data.items()}, w[k], raw[k])
            if not need and np.any(np.isfinite(v) & np.isnan(r)):
                worst += 1
    check('defined where an event of the class has particles, the value that of all events; a replicate loses a point '
          'only where the check was asked for', worst == 0 and 20 < asked < 200, f'{asked} of 200 samples ask')


BINS = [0.3, 0.8, 1.4, 2.0, 2.6]
CLASSES = ('0-10%', '60-90%')


def _toy(seed=5, ne=1200):
    """Multiplicity 100-1400; the particles above 2 GeV of events outside the
    upper fifth removed, so that the class 60-90% has none."""
    cfg = ToyGenConfig(n_events=ne, mult_mean=750, mult_sigma=260, rap_max=1.0, seed=seed, pt_min=0.2, pt_max=2.6,
                       flow={1: dict(kind='crossing', value=0.05, pt0=0.8), 2: dict(kind='const', value=0.12),
                             3: dict(kind='const', value=0.08), 4: dict(kind='const', value=0.08)})
    ev, tr = generate_events(cfg)
    n = np.array([len(e['pt']) for e in ev])
    cut = np.quantile(n, 0.8)
    for e, k in zip(ev, n):
        if k < cut:
            on = e['pt'] < 2.0
            for x in e:
                e[x] = e[x][on]
    return make_qvector_data(ev, tr, n_pt=24, n_harm=9)


def _records():
    eta = {'min': -1.0, 'max': 1.0}
    pt = {'min': BINS[0], 'max': BINS[-1], 'bins': BINS}
    pairs = [list(b) for b in zip(BINS[:-1], BINS[1:])]
    ranges = {'min': BINS[0], 'max': BINS[-1], 'bin_ranges': pairs}
    base = dict(hepdata_file='t.yaml', inspire_id='0', version=1, particle_id={'species': 'charged'}, harmonic=2,
                value_type='v2', dimensionality='differential_pT', kinematic_range={'eta': eta, 'pT': pt},
                centrality={'classes': list(CLASSES), 'eta': [{'min': -0.5, 'max': 0.5}]})
    win = {k: {'eta': {'min': a, 'max': b}} for k, (a, b) in (('A', (-1.0, 0.0)), ('B', (0.0, 1.0)))}
    sub = {k: {'kinematic_range': v} for k, v in win.items()}
    refsub = {k: {'kinematic_range': {**v, 'pT': {'min': 0.2, 'max': 2.0}}} for k, v in win.items()}
    ref = {'eta': [eta], 'pT': {'min': 0.2, 'max': 2.0}}
    corr = dict(base, observable_type='flow_harmonic_correlations')
    diff = {k: dict(record_flow_diff_pt(pairs, order=o, cent_classes=CLASSES, cent_eta=((-0.5, 0.5),)))
            for k, o in (('v2{2}', 2), ('v2{4}', 4), ('v2{6}', 6))}
    r = {
        **diff,
        'v2{2}, pT reference': dict(diff['v2{2}'], flow_reference=ref),
        'scalar product': dict(base, observable_type='flow_vn', method='scalar_product', flow_reference=ref),
        'two subevents': dict(base, observable_type='flow_vn', method='cumulant', cumulant_order=2, particles='AB',
                              subevents=refsub),
        'two subevents, pions': dict(base, observable_type='flow_vn', method='cumulant', cumulant_order=2,
                                     particles='AB', subevents=refsub, particle_id={'species': 'pi+ + pi-'}),
        'even v1': dict(base, observable_type='flow_vn', method='cumulant', cumulant_order=2, harmonic=1,
                        kinematic_range={'eta': eta, 'pT': ranges},
                        v1_even={'fit': 'factorization',
                                 'sign_convention': {'pT': {'min': 1.4, 'max': 2.0}, 'sign': 'positive'}}),
        'mode coupling': dict(corr, correlation_type='mode_coupling', harmonics=[4, 2, 2], quantity='v_mode_coupled',
                              kinematic_range={'eta': eta, 'pT': ranges}, particles='AB', subevents=refsub),
        'flow-vector fluctuations': dict(corr, correlation_type='pT_flow_vector_fluctuations', harmonics=[2],
                                         quantity='v_ratio', kinematic_range={'eta': eta, 'pT': ranges},
                                         flow_reference=ref, particles='AB', subevents=refsub,
                                         four_particle_subevents=win),
        'radial flow': dict(base, observable_type='radial_flow', quantity='v0_pT', particles='AB', subevents=refsub,
                            reference_pT={'min': 0.2, 'max': 2.0}),
        '<pT>': dict(base, observable_type='mean_pT', value_type='mean_pT', dimensionality='integrated',
                     kinematic_range={'eta': eta, 'pT': {'min': BINS[-2], 'max': BINS[-1]}}),
    }
    for x in r.values():
        x.pop('table_rows', None)
    return r


def test_estimators():
    qv = _toy()
    keep = cm.MIN_MEMBERSHIP
    for name, rec in _records().items():
        key = resolve(rec)['compute']
        with contextlib.redirect_stdout(io.StringIO()):         # one line per replicate
            v, e = evaluate(rec, qv=qv, n_blocks=10)
        cm.MIN_MEMBERSHIP = 0.0
        old, _ = evaluate(rec, qv=qv, with_jackknife=False)
        cm.MIN_MEMBERSHIP = keep
        v, e, old = (np.reshape(x, (2, -1)) for x in (v, e, old))
        if name == '<pT>':
            ok = np.isfinite(v[0]).all() and np.isnan(v[1]).all()
        else:
            ok = np.isfinite(v[0]).all() and np.isfinite(v[1, :-1]).all() and np.isnan(v[1, -1])
        d = np.isfinite(v)
        # the scalar product has had its own floor since 04405b220
        had = np.isfinite(old[1, -1]) or key.startswith('vn2_sp')
        check(f'{name} ({key}): undefined where only events outside the class have particles', ok and had
              and np.allclose(v[d], old[d], rtol=1e-12) and np.all(e[d] > 0),
              f'peripheral {np.round(v[1], 3)}, without the rule {np.round(old[1, -1:], 3)}')


def test_empty_class():
    w = np.full(5, 1e-3)
    x = np.arange(5.0)
    check('a class without events: <pT>, dN/deta, dE_T/deta NaN; no particles: <pT> NaN', all(
        np.isnan(a).all() for a in (compute_mean_pt(x, x, w), compute_yield_dNch_deta(x, 1.0, w),
                                    compute_dET_deta(x, 1.0, w), compute_mean_pt(0 * x, 0 * x, np.ones(5)))))


def test_run_pipeline():
    """Kaons of one pT cell in the most central events only, of the next in
    one event of the peripheral class."""
    import h5py
    import test_sim_package as tsp
    from test_ratios import find
    ne = 600
    with tempfile.TemporaryDirectory() as tmp:
        pkg, data, *_ = tsp._package(tmp, 'toy_adapter_members')
        qn, ns = tsp._jetscape_qns(n_ev=ne, seed=13)
        up = np.argsort(qn[:, :, 0].real.sum(axis=(1, 2)) / ns)              # event 0 the most peripheral
        qn, ns = 10.0 * qn[up], ns[up]
        cell = int(np.searchsorted(tsp.PTCUTS, 1.0, side='right'))
        qn[:480, 1, :, cell] = 0.0
        qn[np.arange(ne) != 100, 1, :, cell + 1] = 0.0
        qn[100, 1, :, cell + 1] = 3.0 * ns[100]
        np.save(Path(data) / 'Qns_0.npy', qn)
        np.save(Path(data) / 'Nsamples_0.npy', ns)
        edges = [float(x) for x in tsp.PTCUTS[cell - 1:cell + 4]]
        src = find('data/flow_vn', lambda d: str((d.get('collision_system') or {}).get('reaction')).startswith('AU AU')
                   and abs(float((d.get('collision_system') or {}).get('energy_gev') or 0) - 200) < 1
                   and resolve(d)['compute'] == 'vn2_sp_diff_pT')
        r = {k: x for k, x in src[2].items() if k not in ('table_rows', 'notes', 'eta_gap', 'subevents', 'particles')}
        r.update(harmonic=2, particle_id={'species': 'K+ + K-'}, method='cumulant', cumulant_order=2, value_type='v2{2}',
                 centrality={'classes': ['60-90%'], 'eta': [{'min': -3.9, 'max': -3.0}, {'min': 3.0, 'max': 3.9}]},
                 flow_reference={'pT': {'min': 0.2, 'max': 2.0}},
                 kinematic_range={'eta': {'min': -1.0, 'max': 1.0}, 'pT': {'min': edges[0], 'max': edges[-1], 'bins': edges}})
        yaml.safe_dump(r, open(os.path.join(tmp, 'r.yaml'), 'w'))
        yaml.safe_dump({'records': [{'fpath': os.path.join(tmp, 'r.yaml'), 'doc_index': 0}]},
                       open(os.path.join(tmp, 'm.yaml'), 'w'))
        out = os.path.join(tmp, 'o.h5')
        p = subprocess.run([sys.executable, 'scripts/run_pipeline.py', '--manifest', os.path.join(tmp, 'm.yaml'),
                            '--sim-package', str(pkg), '--design-point', '0', '--variant', 'plain', '--output', out],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode or not os.path.exists(out):
            print(p.stdout[-1500:], p.stderr[-1500:])
        with h5py.File(out, 'r') as f:
            g = next(iter(f.values()))
            x = {k: g[k][()] for k in ('values', 'errors', 'jk_undefined')}
    check('run_pipeline (vn2_single_diff_pT): particles in other classes, undefined; in one event of the class, '
          'counted in jk_undefined', np.array_equal(np.isfinite(x['values']), [True, False, True, True])
          and list(x['jk_undefined']) == [0, 0, 1, 0] and x['errors'][0] > 0 and x['errors'][3] > 0, f'{x}')


if __name__ == '__main__':
    for t in (test_members, test_class_average, test_replicates, test_estimators, test_empty_class, test_run_pipeline):
        print(t.__name__)
        t()
    print(f'\n{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
