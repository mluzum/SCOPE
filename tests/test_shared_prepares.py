"""Records that share their prepared data in run_pipeline.

Records of one compute key that differ only in their centrality classes
(one record per class of a table) prepare the same data: run_pipeline
prepares it once (prepare_key) and masks it once per jackknife replicate
(masked_entries).  Checks:
  - prepare_key: equal for the per-class records of a table; different when
    the acceptance, species, value type, compute key or container differ;
    None for a param it cannot compare;
  - masked_entries: entries of one key get one masked copy, made at the
    first and released after the last of them (entries in between keep
    theirs); entries without a key get their own;
  - mask_data masks per-event arrays in dicts, lists and tuples at any
    depth, and the toy harness uses the same function (until December 2026
    run_pipeline's own copy left arrays held in a list unmasked);
  - run_pipeline end to end on symmetry-plane correlations (Pb+Pb 2.76 TeV,
    ATLAS 1283339, two and three planes), whose numerators are such lists;
  - run_pipeline end to end (toy 2D package, Au+Au 200 GeV): two sets of
    per-class records from data/ (dN/deta(eta) and spectra, whose cores fit
    the spectrum per class), computed together (shared) and each record
    alone: identical values and errors.
Run: python3 tests/test_shared_prepares.py
"""
import collections
import gc
import importlib.util
import os
import subprocess
import sys
import tempfile
import weakref

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
os.chdir(ROOT)

from analysis.dispatcher import extract_measurement_params, resolve  # noqa: E402
from scripts.search_records import generate_manifest, load_records  # noqa: E402

_spec = importlib.util.spec_from_file_location('run_pipeline', os.path.join(ROOT, 'scripts', 'run_pipeline.py'))
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)

results = []


def check(name, cond, detail=''):
    results.append((name, bool(cond)))
    print(('  PASS ' if cond else '  FAIL ') + name + ('' if cond else f'  {detail}'))


def sibling_sets(otype, n=3):
    """Au+Au 200 GeV records of one type, grouped by prepare_key: the first
    group of at least n records with different centrality classes."""
    groups = collections.defaultdict(list)
    for fpath, idx, doc in load_records(f'data/{otype}'):
        cs = doc.get('collision_system') or {}
        if cs.get('reaction') != 'AU AU --> CHARGED X' or abs(float(cs.get('energy_gev') or 0) - 200) > 1:
            continue
        try:
            key = resolve(doc)['compute']
        except ValueError:
            continue
        groups[rp.prepare_key(key, extract_measurement_params(doc), '2d')].append((fpath, idx, doc))
    for pk, v in groups.items():
        classes = {str((d.get('centrality') or {}).get('classes')) for _, _, d in v}
        if pk is not None and len(v) >= n and len(classes) == len(v):
            return v[:n]
    raise RuntimeError(f'no {otype} records sharing a prepare key')


def test_prepare_key():
    sets = sibling_sets('particle_spectra')
    p = [extract_measurement_params(d) for _, _, d in sets]
    key = resolve(sets[0][2])['compute']
    k0 = rp.prepare_key(key, p[0], '2d')
    check('per-class records of a table: one key',
          all(rp.prepare_key(key, q, '2d') == k0 for q in p) and p[0]['cent_classes'] != p[1]['cent_classes'])
    q = dict(p[0])
    q['single_range'] = dict(q['single_range'], pT=(0.3, 2.0))
    check('another pT window: another key', rp.prepare_key(key, q, '2d') != k0)
    q = dict(p[0], particle_id={'species': 'p' if (p[0]['particle_id'] or {}).get('species') != 'p' else 'pi+'})
    check('another species: another key', rp.prepare_key(key, q, '2d') != k0)
    q = dict(p[0], value_type='dN_dpT_dy' if p[0]['value_type'] != 'dN_dpT_dy' else 'invariant_yield')
    check('another value type: another key', rp.prepare_key(key, q, '2d') != k0)
    check('another compute key or container: another key',
          rp.prepare_key('mean_pt', p[0], '2d') != k0 and rp.prepare_key(key, p[0], '3d') != k0)
    q = dict(p[0], differential_bins=[(0.2, 0.4), (0.4, 0.6)])
    q2 = dict(p[0], differential_bins=[[0.2, 0.4], [0.4, 0.6]])
    check('a tuple and a list are told apart', rp.prepare_key(key, q, '2d') != rp.prepare_key(key, q2, '2d'))
    q = dict(p[0], cent_valid=np.ones(3, bool), cent_partial=np.zeros(3, bool), hepdata_file='x.yaml')
    check('centrality and label fields do not enter', rp.prepare_key(key, q, '2d') == k0)
    q = dict(p[0], sp_ref_eta=np.array([0.0, 1.0]))
    check('a param that cannot be compared: no key', rp.prepare_key(key, q, '2d') is None)


def test_masked_entries():
    n = 6
    mask = np.array([1, 0, 1, 1, 0, 1], bool)
    shared = {'Q0': np.arange(n, dtype=float), 'nested': {'s': np.arange(2 * n).reshape(n, 2)}, 'edges': (0, 1)}
    other = {'Q0': np.arange(n, dtype=float) * 10}
    entries = [{'prep_key': 'a', 'data_dict': shared}, {'prep_key': None, 'data_dict': other},
               {'prep_key': 'a', 'data_dict': shared}, {'prep_key': 'b', 'data_dict': other},
               {'data_dict': shared}]
    gen = rp.masked_entries(entries, mask)
    got = []
    _, d0 = next(gen)
    ref = weakref.ref(d0['Q0'])
    got.append(d0)
    for _ in range(4):
        got.append(next(gen)[1])
    check('masked as before (nested arrays, other values kept)',
          np.array_equal(got[0]['Q0'], shared['Q0'][mask]) and
          np.array_equal(got[0]['nested']['s'], shared['nested']['s'][mask]) and got[0]['edges'] == (0, 1)
          and np.array_equal(got[1]['Q0'], other['Q0'][mask]))
    check('one key: one masked copy for its entries', got[2] is got[0])
    check('no key: a copy of its own', got[4] is not got[0] and got[3] is not got[1])
    del got, d0
    gc.collect()
    check('released after the last entry of its key', ref() is None)


def test_mask_data():
    from analysis import jackknife, toy_mc
    n = 7
    mask = np.arange(n) % 3 != 1
    x, y = np.arange(n, dtype=float), np.arange(2.0 * n).reshape(n, 2)
    edges, scalar = np.array([0.0, 1.0, 2.0]), np.array(3.0)
    d = {'num': [x, y], 'pair': (x, 'A', 2), 'deep': [{'z': [x]}], 'edges': edges, 's': scalar, 'planes': [(2, 1)]}
    m = jackknife.mask_data(d, mask)
    check('arrays directly in a list or tuple are masked',
          np.array_equal(m['num'][0], x[mask]) and np.array_equal(m['num'][1], y[mask])
          and np.array_equal(m['pair'][0], x[mask]) and isinstance(m['pair'], tuple))
    check('arrays in a dict in a list are masked', np.array_equal(m['deep'][0]['z'][0], x[mask]))
    check('other values kept', m['edges'] is edges and m['s'] is scalar and m['pair'][1:] == ('A', 2)
          and m['planes'] == [(2, 1)] and len(d['num'][0]) == n)
    check('run_pipeline uses it, and the toy harness has none of its own',
          rp.mask_data is jackknife.mask_data and not hasattr(toy_mc, '_mask_dict'))


def test_pipeline_plane_correlations():
    import h5py
    import yaml
    import test_sim_package as tsp
    from analysis.dispatcher import resolve
    path = ('data/flow_harmonic_correlations/'
            'atlas_flow_harmonic_correlations_plane_correlations_PbPb_2760gev_ins1283339.yaml')
    docs = list(yaml.safe_load_all(open(path)))
    pick = {}
    for i, doc in enumerate(docs):
        if resolve(doc)['compute'] == 'plane_corr_sp' and max(p['harmonic'] for p in doc['planes']) <= 4:
            pick.setdefault(len(doc['planes']), (path, i, doc))
    check('records with two and three planes', sorted(pick) == [2, 3])
    with tempfile.TemporaryDirectory() as tmp:
        pkg, *_ = tsp._package(tmp, 'toy_adapter_planes')
        man = yaml.safe_load((pkg / 'simulation.yaml').read_text())
        man['systems'] = [{'reaction': 'Pb Pb', 'energy_gev': 2760}]
        (pkg / 'simulation.yaml').write_text(yaml.safe_dump(man))
        mf, out = os.path.join(tmp, 'planes.yaml'), os.path.join(tmp, 'planes.h5')
        generate_manifest(list(pick.values()), mf)
        r = subprocess.run([sys.executable, 'scripts/run_pipeline.py', '--sim-package', str(pkg), '--variant',
                            'plain', '--design-point', '0', '--type', 'flow_harmonic_correlations',
                            '--n-jk-blocks', '10', '--manifest', mf, '--output', out], capture_output=True, text=True)
        check('run_pipeline computes them with its jackknife', r.returncode == 0)
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-1500:])
            return
        with h5py.File(out, 'r') as f:
            g = [g for g in f.values() if 'labels' in g]
            v, e = np.concatenate([x['values'][:] for x in g]), np.concatenate([x['errors'][:] for x in g])
            n = len(np.unique(np.concatenate([x['label_record'][:] for x in g])))
        ok = np.isfinite(v)
        check(f'both records present, finite values with errors ({ok.sum()} of {len(v)})',
              n == 2 and ok.sum() > 0 and np.all(e[ok] > 0))


def _by_record(path):
    import h5py
    out = {}
    with h5py.File(path, 'r') as f:
        for g in f.values():
            if 'labels' not in g:
                continue
            for i, k in enumerate(g['label_record'][:]):
                eg = g[f'exp_{k}']
                key = (os.path.basename(str(eg.attrs['record_file'])), int(eg.attrs['doc_index']))
                out.setdefault(key, []).append((g['labels'][i], g['values'][i], g['errors'][i]))
    return out


def test_pipeline():
    import test_sim_package as tsp
    a, b = sibling_sets('particle_yields'), sibling_sets('particle_spectra')
    print(f'  {a[0][0]}: docs {[i for _, i, _ in a]};  {b[0][0]}: docs {[i for _, i, _ in b]}')
    with tempfile.TemporaryDirectory() as tmp:
        pkg, *_ = tsp._package(tmp, 'toy_adapter_shared')
        joint, alone = os.path.join(tmp, 'joint.yaml'), os.path.join(tmp, 'alone.yaml')
        generate_manifest(a + b, joint)
        generate_manifest([a[1], b[2]], alone)        # records that reuse data in the joint run
        base = [sys.executable, 'scripts/run_pipeline.py', '--sim-package', str(pkg), '--variant', 'plain',
                '--design-point', '0', '--type', 'particle_yields', 'particle_spectra', '--n-jk-blocks', '10']
        runs = {}
        for name, mf in (('joint', joint), ('alone', alone)):
            out = os.path.join(tmp, f'{name}.h5')
            r = subprocess.run(base + ['--manifest', mf, '--output', out], capture_output=True, text=True)
            runs[name] = (r, out)
        ok = all(r.returncode == 0 for r, _ in runs.values())
        check('both runs succeed', ok)
        if not ok:
            for r, _ in runs.values():
                print(r.stdout[-1500:], r.stderr[-1500:])
            return
        check('joint run: 4 records reuse an earlier one\'s prepared data',
              runs['joint'][0].stdout.count('Prepared data shared') == 4)
        check('alone: none shared', 'Prepared data shared' not in runs['alone'][0].stdout)
        j, s = _by_record(runs['joint'][1]), _by_record(runs['alone'][1])
        check('all six records computed', len(j) == 6 and len(s) == 2, f'{sorted(j)} {sorted(s)}')
        same = bool(s) and all(
            k in j and len(j[k]) == len(v) and all(x[0] == y[0] for x, y in zip(j[k], v))
            and np.allclose([x[1] for x in j[k]], [y[1] for y in v], rtol=1e-12, atol=0, equal_nan=True)
            and np.allclose([x[2] for x in j[k]], [y[2] for y in v], rtol=1e-12, atol=0, equal_nan=True)
            for k, v in s.items())
        check('shared data: the values and errors of each record alone', same)
        check('each record has finite values', all(np.isfinite([x[1] for x in v]).any() for v in s.values()))


if __name__ == '__main__':
    for t in (test_prepare_key, test_masked_entries, test_mask_data, test_pipeline_plane_correlations,
              test_pipeline):
        print(t.__name__)
        t()
    failed = [n for n, ok in results if not ok]
    print(f'\n{len(results) - len(failed)}/{len(results)} passed')
    if failed:
        raise SystemExit('FAILED: ' + ', '.join(failed))
