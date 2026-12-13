#!/usr/bin/env python3
"""Curate STAR's v_3^2{2} from 7.7 to 200 GeV, INSPIRE 1414638.

L. Adamczyk et al. (STAR), "Beam energy dependence of the third harmonic of
azimuthal correlations in Au+Au collisions at RHIC", PRL 116, 112302 (2016),
arXiv:1601.01999.

From the paper:
- v_n^2{2} = <cos n(phi_1 - phi_2)> over the distinct pairs of charged
  hadrons with pT > 0.2 GeV/c and |eta| < 1 (Eq. 1), events weighted by
  their pairs, corrected to a perfect acceptance; nine RefMult classes
  (|eta| < 0.5), 0-5% ... 70-80%;
- Fig. 1 (Tables 1-72): v_3^2{2} vs Delta eta = eta_1 - eta_2, 0.05-wide
  bins from 0.05 to 2 (the tabulated points are their centres); statistical
  errors only (caption);
- Fig. 2 (Tables 73-80): v_3^2{2} averaged over all pairs (Eq. 2) after
  subtracting a narrow Gaussian in Delta eta fitted around zero (quantum
  interference, Coulomb); statistical and systematic errors.  The Npart
  axis is the 200 GeV Glauber value of each class, used for every energy
  (one order of classes).

Records (public): the integrated v_3^2{2} per energy (cumulant order 2 as
its signed square, cumulant_combination square; the model's distinct
pairs of the window, without the experiment's Gaussian subtraction, whose
peak a model without quantum statistics lacks) and v_3^2{2}(Delta eta) per
energy and class (dimensionality differential_delta_eta).  Not curated:
Table 81 (a figure note), the Npart-scaled and n_ch,PP-scaled replots
(Figs. 2 y axis, 3, 4).

Run from the repository root:
    python scripts/curate_star_bes_v3.py
"""
import glob
import os
import re

import yaml

RAW = glob.glob('hepdata_raw/records/ins1414638/HEPData-ins1414638-v*-yaml')[0]
VERSION = int(RAW.rsplit('-v', 1)[1].split('-')[0])
CITE = 'L. Adamczyk et al. (STAR), PRL 116, 112302 (2016), arXiv:1601.01999'
CLASSES = ['0-5%', '5-10%', '10-20%', '20-30%', '30-40%', '40-50%', '50-60%', '60-70%', '70-80%']
NPART_200 = [350.6, 298.6, 234.3, 167.6, 117.1, 78.3, 49.3, 28.8, 15.7]
REFMULT = {'estimator': {'name': 'RefMult', 'observable': 'Nch', 'detector': 'TPC'},
           'eta': [{'min': -0.5, 'max': 0.5}]}
WINDOW = {'eta': {'min': -1.0, 'max': 1.0}, 'pT': {'min': 0.2, 'max': 100.0}}
OUT = 'data/flow_vn/star_flow_vn_v3_beam_energy_AuAu_7.7_200gev_ins1414638.yaml'


def energy(q):
    e = float(q)
    return int(e) if e == int(e) else e


def base(hf, label, e, classes):
    return {'observable_type': 'flow_vn', 'inspire_id': '1414638', 'version': VERSION, 'hepdata_file': hf,
            'dv_index': 0, 'hepdata_table_label': label,
            'collision_system': {'energy_gev': float(e), 'reaction': 'AU AU --> CHARGED X'},
            'centrality': {'classes': classes, **REFMULT}, 'particle_id': {'species': 'charged'},
            'kinematic_range': {k: dict(v) for k, v in WINDOW.items()},
            'harmonic': 3, 'method': 'cumulant', 'cumulant_order': 2,
            'cumulant_combination': {'kind': 'square', 'orders': [2]}}


def main():
    sub = [x for x in yaml.safe_load_all(open(os.path.join(RAW, 'submission.yaml'))) if x and 'data_file' in x]
    docs = []
    for s in sub:
        hf = s['data_file']
        k = int(re.match(r'Table(\d+)\.yaml', hf).group(1))
        if k > 80:
            continue                                              # Table 81: a figure note
        t = yaml.safe_load(open(os.path.join(RAW, hf)))
        assert len(t['dependent_variables']) == 1, hf
        dv = t['dependent_variables'][0]
        q = {x['name']: x['value'] for x in dv['qualifiers']}
        e = energy(q['SQRT(S)/NUCLEON'])
        vals = t['independent_variables'][0]['values']
        if k <= 72:                                               # v_3^2{2}(Delta eta), one class
            lo, hi = (float(x) for x in q['CENTRALITY'].split('-'))
            cls = f'{lo:g}-{hi:g}%'
            assert cls in CLASSES, (hf, cls)
            pts = [float(v['value']) for v in vals]
            assert all(abs(p - (0.075 + 0.05 * i)) < 1e-9 for i, p in enumerate(pts)), (hf, pts[:3])
            assert all(len(v.get('errors', [])) == 1 for v in dv['values']), hf
            d = base(hf, f"v_3^2{{2}}(Delta eta), {cls}, {e} GeV", e, [cls])
            d['kinematic_range']['delta_eta'] = {'min': 0.05, 'max': 2.0, 'points': pts, 'point_window': 0.05}
            d.update({'dimensionality': 'differential_delta_eta', 'value_type': dv['header']['name'],
                      'notes': {'value': f'{CITE}, Fig. 1. <cos 3(phi_1 - phi_2)> of the charged pairs (pT > 0.2 '
                                         f'GeV/c, |eta| < 1) in 0.05-wide bins of |Delta eta| from 0.05 to 2 (the '
                                         f'tabulated points are the bin centres), {cls}, {e} GeV; events weighted '
                                         'by their pairs.  The data include the narrow peak at small Delta eta '
                                         '(quantum interference, Coulomb), which a model without them lacks. '
                                         'Errors: statistical only (caption).'}})
        else:                                                     # integrated v_3^2{2} vs centrality
            npart = [float(v['value']) for v in vals]
            assert npart == NPART_200, (hf, npart)
            d = base(hf, f"v_3^2{{2}} vs centrality, {e} GeV", e, list(CLASSES))
            d.update({'dimensionality': 'integrated', 'value_type': dv['header']['name'],
                      'notes': {'value': f'{CITE}, Fig. 2. v_3^2{{2}} averaged over all charged pairs (pT > 0.2 '
                                         f'GeV/c, |eta| < 1; Eq. 2), {e} GeV, after subtracting a narrow Gaussian '
                                         'in Delta eta (quantum interference, Coulomb) fitted with a wider one; '
                                         'computed as the distinct-pair c_3{2} of the window (no such peak in the '
                                         'model).  Classes from the 200 GeV <N_part> of the axis, the same order '
                                         'at every energy (paper).  The upper pT limit is not stated: 100 GeV/c. '
                                         'Errors: statistical and systematic.'}})
        docs.append(d)
    docs.sort(key=lambda d: (d['dimensionality'] != 'integrated', d['collision_system']['energy_gev'],
                             CLASSES.index(d['centrality']['classes'][0])))
    with open(OUT, 'w') as fh:
        yaml.safe_dump_all(docs, fh, sort_keys=False, default_flow_style=False, width=120)
    n_int = sum(d['dimensionality'] == 'integrated' for d in docs)
    print(f'{OUT}: {len(docs)} records ({n_int} integrated, {len(docs) - n_int} vs Delta eta)')


if __name__ == '__main__':
    main()
