"""The error of empty spectra points: the yield of one particle.

A pT bin in which a class holds no particle has the value 0 in every
jackknife replicate, so the jackknife gives it no error.  Its error is the
yield y1 at which the effective count is one, y1 = sum(w^2/n) / (sum w)^2
(event weights w, n particlizations) times what one particle counts
(pipeline_dispatch.spectra_empty_error).  Checks:
  - equal events, 2D (eta, y and y_pi windows) and 3D, both spectrum forms, a
    whole-cell bin: the error equals the value the pipeline gives after one
    particle is added to one event;
  - unequal class weights and particlizations: Poisson draws at the yield y1
    scatter by y1;
  - bins inside one empty wide cell: each has the error of one particle in
    the bin (no particle in the cell is no particle in any of its bins);
  - a cell whose only particle belongs to an event of negligible weight is
    empty; bins that cut a cell with particles are not, however small their
    share, and keep the jackknife's error; so do all bins with particles;
  - run_pipeline (toy 2D package) stores the part in empty_error, included in
    errors and covariance; covariance_from_replicates with it equals the full
    covariance; an empty numerator of compute_ratios has the error over the
    denominator, a ratio over an empty denominator is NaN; collect_campaign
    carries empty_error, and the selection counts such points as noise.
Run: python3 tests/test_empty_spectra_points.py
"""
import copy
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

from analysis.dispatcher import extract_measurement_params  # noqa: E402
from analysis.jackknife import covariance_from_replicates  # noqa: E402
from analysis.observable_selection import quality, select  # noqa: E402
from analysis.pipeline_dispatch import PIPELINE_DISPATCH, _get_species_selection, spectra_empty_error  # noqa: E402
from analysis.ratios import empty_ratio_errors  # noqa: E402
from analysis.toy_mc import ToyGenConfig, evaluate, generate_events, make_qgrid_data, make_qvector_data  # noqa: E402

results = []
_CACHE = {}
ENTRY = PIPELINE_DISPATCH['spectra_invariant_yield']
BINS = [[0.4, 0.6], [1.0, 1.4], [2.4, 2.6], [2.6, 2.8], [2.8, 3.0]]       # 2.6-2.8 emptied
WINDOWS = {'eta': {'eta': {'min': -0.5, 'max': 0.5}}, 'y': {'y': {'min': -0.5, 'max': 0.5}},
           'y_pi': {'y': {'min': -0.5, 'max': 0.5, 'mass': 0.13957}}}


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}")


def containers():
    """Toy containers of 0.2 GeV cells to 3 GeV, the 2.6-2.8 GeV cell emptied."""
    if not _CACHE:
        cfg = ToyGenConfig(n_events=400, mult_mean=1500, mult_sigma=150, seed=29, rap_max=1.0, pt_min=0.0,
                           pt_max=3.0, flow={2: dict(kind='const', value=0.05)})
        ev, tr = generate_events(cfg)
        _CACHE['3d'] = make_qgrid_data(ev, tr, n_eta=20, n_pt=15, n_harm=3, eta_half=2.0)
        _CACHE['2d'] = make_qvector_data(ev, tr, n_pt=15, n_harm=3)
        _CACHE['3d'].Qn[:, :, 13] = 0.0
        _CACHE['2d'].Qn[:, :, :, 13] = 0.0
    return _CACHE


def rec(window='eta', bins=BINS, form='invariant_yield', species='charged'):
    return {'observable_type': 'particle_spectra', 'inspire_id': '0', 'version': 1, 'hepdata_file': 'toy.yaml',
            'value_type': form, 'observable': 'invariant_yield', 'particle_id': {'species': species},
            'centrality': {'classes': ['0-100%'], 'eta': [{'min': -2.0, 'max': -1.5}, {'min': 1.5, 'max': 2.0}]},
            'kinematic_range': dict(WINDOWS[window], pT={'min': bins[0][0], 'max': bins[-1][1], 'bin_ranges': bins})}


def prepared(kind, record, container=None):
    c = container if container is not None else containers()[kind]
    if kind == '3d':
        from analysis.pipeline_dispatch import container_for_prepare
        c = container_for_prepare(c, extract_measurement_params(record), ENTRY)
    return ENTRY[f'prepare_data_{kind}'](c, extract_measurement_params(record))


def test_one_particle():
    for kind, window, form in (('2d', 'eta', 'invariant_yield'), ('2d', 'eta', 'dN_dpT_dy'), ('2d', 'y', 'dN_dpT_dy'),
                               ('2d', 'y_pi', 'invariant_yield'), ('3d', 'eta', 'invariant_yield'),
                               ('3d', 'eta', 'dN_dpT_dy')):
        r = rec(window, form=form)
        c = copy.deepcopy(containers()[kind])
        w = np.ones(c.n_events)
        e = spectra_empty_error(prepared(kind, r, c), w)
        # one more particle in the empty cell of one event (2D: of each charged
        # species, whose shares of the plateau the error averages)
        if kind == '2d':
            rows = _get_species_selection({'species': 'charged'}, c)[0]
            for s in rows:
                c.Qn[s, s, 0, 13] += 1.0
            per = len(rows)
        else:
            c.Qn[7, 9, 13, 0] += 1.0
            per = 1
        v = ENTRY['core_fn'](prepared(kind, r, c), w)
        check(f'{kind} {window} {form}: the error of the empty bin = the value one particle gives',
              e[3] > 0 and np.isclose(e[3], v[3] / per, rtol=1e-10) and not e[[0, 1, 2, 4]].any(),
              f'{e[3]:.4e} vs {v[3] / per:.4e}')


def test_unequal_events():
    c = copy.deepcopy(containers()['2d'])
    rng = np.random.default_rng(3)
    c.nsamples = rng.integers(20, 900, c.n_events).astype(float)
    w = rng.lognormal(0.0, 1.5, c.n_events) * (rng.random(c.n_events) < 0.5)
    d = prepared('2d', rec(), c)
    e = spectra_empty_error(d, w)[3]
    norm = d['one_particle'][3] / (2 * np.pi * d['pt_centers'][3] * d['pt_widths'][3] * d['delta_eta'])
    y1 = e / norm                                   # counts per event
    n = rng.poisson(y1 * c.nsamples, (40000, c.n_events))
    est = (n / c.nsamples) @ w / w.sum()
    check('unequal weights and particlizations: draws at the yield y1 scatter by y1',
          abs(est.std() / y1 - 1) < 0.05 and abs(est.mean() / y1 - 1) < 0.05,
          f'mean {est.mean() / y1:.3f}, scatter {est.std() / y1:.3f}')


def test_which_bins():
    c = copy.deepcopy(containers()['2d'])
    fine = [[2.4, 2.6], [2.6, 2.65], [2.65, 2.7], [2.7, 2.8], [2.8, 3.0]]
    w = np.ones(c.n_events)
    d = prepared('2d', rec(bins=fine), c)
    e = spectra_empty_error(d, w)
    want = np.array([1.0 / (2 * np.pi * 0.5 * (a + b) * (b - a)) for a, b in fine[1:4]])
    got = e[1:4] / want
    check('bins inside an empty cell: one particle in each bin', np.allclose(got / got[0], 1, rtol=1e-12) and not e[[0, 4]].any())
    c.Qn[0, 0, 0, 13] = 5.0                          # five particles, in one event
    d = prepared('2d', rec(bins=fine), c)
    check('a cell with particles: none of its bins is empty', not spectra_empty_error(d, w).any())
    tail = w.copy()
    tail[0] = 1e-40
    v, e1 = ENTRY['core_fn'](d, tail), spectra_empty_error(d, tail)
    check('particles of an event of weight 1e-40 only: the bins are empty',
          np.all((v[1:4] > 0) & (v[1:4] < 1e-30)) and np.allclose(e1[1:4], e[1:4], rtol=0.01) and not e1[[0, 4]].any())


def test_harness():
    for kind in ('2d', '3d'):
        c = containers()[kind]
        kw = {'grid': c} if kind == '3d' else {'qv': c}
        v, e = evaluate(rec(), cent_method='simple', **kw)
        saved = ENTRY.pop('empty_error_fn')
        try:
            v0, e0 = evaluate(rec(), cent_method='simple', **kw)
        finally:
            ENTRY['empty_error_fn'] = saved
        o = [0, 1, 2, 4]
        check(f'{kind}: the empty bin 0 with an error, 0 +- 0 without it; the others unchanged',
              v[3] == 0 and e[3] > 0 and e0[3] == 0 and np.array_equal(v, v0) and np.array_equal(e[o], e0[o]))


def test_ratio_errors():
    e, u = empty_ratio_errors([0.0, 0.0, 2.0, 2.0, 0.0], [4.0, 0.0, 0.0, 4.0, 4.0], [0.2, 0.2, 0.0, 0.0, 0.2],
                              [0.0, 0.3, 0.3, 0.0, 0.0], mean=[False, False, False, False, True])
    check('ratio: e_n / d over a denominator with particles, undefined over an empty one, half in a mean',
          np.allclose(e, [0.05, 0.0, 0.0, 0.0, 0.1]) and list(u) == [False, True, True, False, False], f'{e} {u}')


def test_pipeline():
    import h5py
    import test_sim_package as tsp
    from test_ratios import find, ratio_record
    with tempfile.TemporaryDirectory() as tmp:
        pkg, data, *_ = tsp._package(tmp, 'toy_adapter_empty')
        qn, ns = tsp._jetscape_qns(n_ev=1500, seed=5)
        PTCUTS = tsp.PTCUTS
        cell = int(np.searchsorted(PTCUTS, 1.0, side='right'))       # the first cell above 1 GeV: no kaons
        qn[:, 1, :, cell] = 0.0
        np.save(Path(data) / 'Qns_0.npy', qn)
        np.save(Path(data) / 'Nsamples_0.npy', ns)
        lo, hi = float(PTCUTS[cell]), float(PTCUTS[cell + 1])
        bins = [[float(PTCUTS[cell - 1]), lo], [lo, hi], [hi, float(PTCUTS[cell + 2])]]
        spec = find('data/particle_spectra', lambda d: str((d.get('collision_system') or {}).get('reaction')).upper()
                    .replace(' ', '').startswith('AUAU')
                    and abs(float((d.get('collision_system') or {}).get('energy_gev') or 0) - 200) < 1
                    and str((d.get('particle_id') or {}).get('species')) == 'charged'
                    and 'eta' in (d.get('kinematic_range') or {}) and d.get('value_type') == 'invariant_yield')
        paths = {}
        for name, species in (('K', 'K+'), ('pi', 'pi+')):
            s = copy.deepcopy(spec[2])
            s.pop('table_rows', None)
            s['centrality']['classes'] = ['0-20%']
            s['particle_id'] = {'species': species}
            s['kinematic_range'] = {'eta': {'min': -0.5, 'max': 0.5},
                                    'pT': {'min': bins[0][0], 'max': bins[-1][1], 'bin_ranges': bins}}
            paths[name] = os.path.join(tmp, f'{name}.yaml')
            yaml.safe_dump(s, open(paths[name], 'w'))
        kr = {'pT': {'min': bins[0][0], 'max': bins[-1][1], 'bin_ranges': bins}}
        recs = [ratio_record(n, (paths[a], 0), (paths[b], 0), ratio_type='particle_ratio', scale=0.5,
                             centrality={'classes': ['0-20%']}, kinematic_range=kr)
                for n, a, b in (('K_pi', 'K', 'pi'), ('pi_K', 'pi', 'K'))]
        rfile = os.path.join(tmp, 'ratios.yaml')
        yaml.safe_dump_all(recs, open(rfile, 'w'))
        work, out = os.path.join(tmp, 'work'), os.path.join(tmp, 'ratios.h5')
        side = ['--num-package', str(pkg), '--num-design-point', '0', '--num-variant', 'plain',
                '--den-package', str(pkg), '--den-design-point', '0', '--den-variant', 'plain']
        r = subprocess.run([sys.executable, 'scripts/compute_ratios.py', '--ratio-records', rfile, *side,
                            '--n-jk-blocks', '10', '--output', out, '--work-dir', work],
                           cwd=ROOT, capture_output=True, text=True)
        check('compute_ratios runs', r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:] if r.returncode else '')
        if r.returncode:
            return

        def read(path):
            with h5py.File(path, 'r') as f:
                g = next(x for x in f.values() if 'values' in x and len(x['values']))
                return {k: g[k][()] for k in g if isinstance(g[k], h5py.Dataset)}
        n = read(os.path.join(work, 'num.h5'))
        kaon = np.array([s.decode().split('[')[0].count(f'{lo:.2f}-{hi:.2f}') > 0 for s in n['labels']]) & (n['values'] == 0)
        jk = np.sqrt(np.diag(covariance_from_replicates(n['jk_replicates'])))
        check('run_pipeline: one empty point, its error in empty_error and errors, no replicate shows it',
              kaon.sum() == 1 and np.array_equal(n['empty_error'] > 0, kaon) and jk[kaon] == 0
              and np.allclose(n['errors'], np.hypot(jk, n['empty_error']), rtol=1e-10))
        full = os.path.join(tmp, 'full.h5')
        manifest = os.path.join(work, 'num_manifest.yaml')
        r = subprocess.run([sys.executable, 'scripts/run_pipeline.py', '--manifest', manifest, '--sim-package', str(pkg),
                            '--design-point', '0', '--variant', 'plain', '--n-jk-blocks', '10', '--output', full],
                           cwd=ROOT, capture_output=True, text=True)
        c = read(full)
        check('the full covariance holds it; covariance_from_replicates with empty_error equals it',
              r.returncode == 0 and np.allclose(np.sqrt(np.diag(c['covariance'])), c['errors'], rtol=1e-10)
              and np.allclose(covariance_from_replicates(n['jk_replicates'], n['empty_error']), c['covariance'],
                              rtol=1e-9, atol=1e-12 * np.abs(c['covariance']).max()))
        q = read(out)
        k = [i for i, s in enumerate(q['labels']) if s.decode().startswith('K_pi')]
        p = [i for i, s in enumerate(q['labels']) if s.decode().startswith('pi_K')]
        want = 0.5 * n['empty_error'][kaon][0] / q['denominator_values'][k[1]]
        check('an empty numerator: 0 with the error over the denominator (and the scale)',
              q['values'][k[1]] == 0 and np.isclose(q['errors'][k[1]], want, rtol=1e-10)
              and np.isclose(q['covariance'][k[1], k[1]], want ** 2, rtol=1e-10) and np.all(q['values'][[k[0], k[2]]] > 0))
        check('an empty denominator: NaN, the other bins defined',
              np.isnan(q['values'][p[1]]) and np.isnan(q['errors'][p[1]]) and np.all(np.isfinite(q['errors'][[p[0], p[2]]])))
        runs, table = os.path.join(tmp, 'runs'), os.path.join(tmp, 'table.h5')
        os.makedirs(runs)
        os.replace(os.path.join(work, 'num.h5'), os.path.join(runs, 'dp0.h5'))
        r = subprocess.run([sys.executable, 'scripts/collect_campaign.py', runs, '--output', table, '--replicates'],
                           cwd=ROOT, capture_output=True, text=True)
        with h5py.File(table, 'r') as f:
            check('collect_campaign carries empty_error', r.returncode == 0
                  and np.array_equal(np.sort(f['empty_error'][0]), np.sort(n['empty_error'])))


def test_selection():
    v = np.array([[0.0, 1.0], [0.0, 1.0], [2.0, 1.0]])
    e = np.array([[0.5, 0.1], [0.5, 0.1], [0.1, 0.1]])
    q = quality(v, e, [1.0, 1.0], [0.2, 0.2])
    sel, why = select(q, max_rel_error=0.5)
    check('an observable empty in most runs is rejected as noise', list(sel) == [False, True] and why[0] == 'rel_noise',
          f"{q['median_rel_error']}")


if __name__ == '__main__':
    for t in (test_one_particle, test_unequal_events, test_which_bins, test_harness, test_ratio_errors, test_selection,
              test_pipeline):
        print(t.__name__)
        t()
    print(f'\n{sum(results)}/{len(results)} passed')
    sys.exit(0 if all(results) else 1)
