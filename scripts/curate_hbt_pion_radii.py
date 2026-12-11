#!/usr/bin/env python3
"""Curate identical-pion femtoscopy (HBT radii, Levy parameters,
azimuthally sensitive radii) at Au+Au 200 GeV and Pb+Pb 2.76/5.02 TeV.

Records: observable_type femtoscopy (observables/femtoscopy.yaml), computed
from per-event HBT pair sums (analysis/hbt.py): the model's correlation
function in the record's pair K_T bins, fitted with the record's function
over the record's |q| range, without Coulomb (removed by the experiments,
Bowler-Sinyukov unless noted) or a background.  lambda, R_inv (pair rest
frame), kaons and protons are not curated (not computed: the sums give
lambda 1-8% high; R_inv is a pair-rest-frame fit; kaon and proton fits
need final-state models).  Where a paper does not state its fit range, the
record states the curation's choice (fit.q_range_note).

Papers (arXiv; details from the papers' texts and the HEPData records):
- STAR 664843 (nucl-ex/0411036, PRC 71 044906): pi+pi+ and pi-pi- 3D LCMS,
  |y| < 0.5, 0.15 < pT < 0.8; k_T = (|p1T| + |p2T|)/2 bins 0.15-0.25-0.35-
  0.45-0.60 (and 0.05 GeV bins to 0.5, 0.5-0.6 at 0-5%, Fig. 14);
  Bowler-Sinyukov, Coulomb from a 5 fm spherical source, R_os = 0 in the
  integrated fit; correlation functions to |q| = 0.15 GeV (fit range not
  stated: 0.15); RefMult classes.  Fig. 20 (radii vs m_T, six classes),
  Fig. 14 (0-5%, each charge).  Fig. 17 repeats Fig. 20 with lambda;
  Figs. 8, 18 are superseded by 635102 (same data, both charges).
- STAR 635102 (nucl-ex/0312009, PRL 93 012301): azimuthally sensitive
  HBT, pi+- combined, |y| < 0.5, R_os in the fit; Psi_2 from the TPC
  tracks, every q bin corrected for the resolution and the bin width.
  Fig. 1 (R^2 at 12 angles, k_T 0.15-0.6, 0-5, 10-20, 40-80%), Fig. 2 (4
  angles, 20-30%, four k_T bins), Fig. 3 (R^2_{mu,0} and R^2_{mu,2} ratios vs
  N_part: 0-5, 5-10, 10-20, 20-30, 30-80%, three k_T bins).
- STAR 1286656 (arXiv:1403.4972, PRC 92 014904): the beam energy scan;
  here 200 GeV.  pi+- combined, |y| < 0.5, 0.15 < pT < 0.8, k_T = |pT1 +
  pT2|/2; Bowler-Sinyukov, R_os and R_ol free, fit range 0.15 GeV.  Fig. 8
  (radii vs m_T, eight classes 0-70%), Fig. 24.2 (HHLW-corrected Fourier
  coefficients vs N_part, k_T 0.15-0.6, 0-40%).
- PHENIX 642225 (nucl-ex/0401003, PRL 93 152302): pi+pi+ (Fig. 2a, 3a)
  and pi-pi- (2b, 3b; HEPData figures 3a/3b and 4a/4b are the paper's Fig.
  2 and 3, left pi+pi+ and right pi-pi-), |eta| < 0.35, 0.2 < p < 2.0;
  the core-halo (Bowler-Sinyukov) fits, no cross terms, range not stated
  (0.15).  k_T dependence at 0-30%, centrality dependence at k_T 0.2-2.0.
- PHENIX 1362210 (arXiv:1504.05168, PRC 92 034914): pi+ and pi- separate,
  |eta| < 0.35, R_os in the fit, range not stated (0.15); Fig. 3 (radii
  vs <m_T>, edges not stated: the points), Fig. 9 (R^2 vs phi - Psi_2 at
  four angles, lambda fixed to its average, Psi_2 from the RXN, 1 < |eta|
  < 2.8, A and B corrected), Fig. 12a (oscillation amplitudes vs m_T).
- PHENIX 1279634 (arXiv:1401.7680, PRL 112 222301): pi+- combined, |eta| <
  0.35, R_os in the fit; R^2 vs phi - Psi_2 and phi - Psi_3 (8 bins, k_T
  0.2-2.0, 0-10% and 20-30%; Fig. 1), R^2_{mu,3}/R^2_{mu,0} vs k_T (Fig. 3).
  Fig. 2 (vs eps_n, classes not stated) is not curated.
- PHENIX 1624209 (arXiv:1709.05649, PRC 97 064911) and 2806798
  (arXiv:2407.08586): 1D Levy fits in Q = |q_LCMS|, 1 + lambda exp(-(RQ)^
  alpha) with Coulomb, |eta| < 0.35, pT > 0.16; 0-30% (each charge) and six
  classes (both charges); the range per m_T bin by a stability criterion
  (not stated): 0.015-0.3 GeV, the paper's example fit at m_T 0.34
  (HEPData figure 3a).
- ALICE 881884 (arXiv:1012.4035, PLB 696 328): 0-5%, |eta| < 0.8, k_T
  0.2-0.3-...-0.8-1.0, Bowler-Sinyukov, R_ol fitted, consistent with zero
  and set to zero, fit range 0-0.3 GeV.
- ALICE 1384807 (arXiv:1507.06842, PRC 93 024905): seven classes 0-60%,
  0.14 < pT < 2.0, |eta| < 0.8, same k_T bins, Bowler-Sinyukov without
  cross terms; normalization over 0-0.25 GeV, the fit range varied with
  multiplicity and k_T (not stated: 0.25).  R_inv is not curated.
- ALICE 1512303 (arXiv:1702.01612, PRL 118 222301) and 1664538
  (arXiv:1803.10594, PLB 785 320): azimuthal HBT relative to Psi_2 and
  Psi_3 (pairs in one TPC half, the plane from the other), 0.15 < pT < 1.5,
  k_T 0.2-0.3-0.4-0.5-0.7, R_os, R_ol, R_sl and lambda free; the
  amplitudes corrected for the resolution (the R^2 tables vs angle are not
  corrected and are not curated); range not stated (0.25).  R^2_{mu,0} and
  relative amplitudes vs centrality (0-50%), R^2_{mu,3} as well.  (1512303
  tabulates the k_T ranges of Tables 21-52 as an empty qualifier, in the
  paper's order: 0.2-0.3, 0.3-0.4, 0.4-0.5, 0.5-0.7.)
- CMS 2670243 (arXiv:2306.11574): 1D Levy in |q_LCMS| of unidentified
  like-sign hadrons with the pion mass, pT > 0.5, |eta| < 0.95, m_T bins
  0.52-1.91 GeV (K_T 0.5-1.9), six classes 0-60%; the fit range per class
  and K_T (q_min 0.024-0.067, q_max 0.12-0.55 GeV, not tabulated): 0.025-
  0.3 GeV.  The model's like-sign pions stand for the hadron pairs (non-
  pion pairs add no Bose-Einstein enhancement and lower lambda only).

Run from the repository root:  python3 scripts/curate_hbt_pion_radii.py
"""
import glob
import os
import re
import sys

import yaml

sys.path.insert(0, os.getcwd())

try:
    from yaml import CSafeLoader as Loader
except ImportError:
    from yaml import SafeLoader as Loader

PI = 3.141592653589793
OUT = 'data/femtoscopy'

STAR_CENT = {'name': 'RefMult', 'observable': 'Nch', 'detector': 'TPC'}
STAR_ETA = [{'min': -0.5, 'max': 0.5}]
PHENIX_CENT = {'name': 'BBC', 'observable': 'amplitude', 'detector': 'BBC'}
PHENIX_ETA = [{'min': -3.9, 'max': -3.0}, {'min': 3.0, 'max': 3.9}]
ALICE_CENT = {'name': 'V0M', 'observable': 'amplitude', 'detector': 'V0'}
ALICE_ETA = [{'min': -3.7, 'max': -1.7}, {'min': 2.8, 'max': 5.1}]
CMS_CENT = {'name': 'HF', 'observable': 'ET', 'detector': 'HF'}
CMS_ETA = [{'min': -5.2, 'max': -2.9}, {'min': 2.9, 'max': 5.2}]
AUAU = {'energy_gev': 200.0, 'reaction': 'AU AU --> PI PI X'}
PBPB276 = {'energy_gev': 2760.0, 'reaction': 'PB PB --> PI PI X'}
PBPB502 = {'energy_gev': 5020.0, 'reaction': 'PB PB --> CHARGED X'}


def raw(ins):
    d = glob.glob(f'hepdata_raw/records/ins{ins}/HEPData-ins{ins}-v*-yaml')[0]
    return d, int(d.rsplit('-v', 1)[1].split('-')[0])


def tables(ins):
    d, _ = raw(ins)
    return {s['name']: s for s in yaml.load_all(open(os.path.join(d, 'submission.yaml')), Loader=Loader)
            if s and 'data_file' in s}


def load(ins, data_file):
    d, _ = raw(ins)
    return yaml.load(open(os.path.join(d, data_file)), Loader=Loader)


def kbins(edges):
    return [{'min': float(a), 'max': float(b)} for a, b in zip(edges[:-1], edges[1:])]


def centrality(classes, est, eta, note=None):
    c = {'classes': list(classes), 'estimator': dict(est), 'eta': [dict(e) for e in eta]}
    if note:
        c['notes'] = note
    return c


def record(ins, sub, dv, value_type, system, cent, pair, pair_kT, fit, kr, label, notes,
           dimensionality='differential_kT', azimuthal=None, observable='hbt_radii'):
    _d, version = raw(ins)
    r = {'observable_type': 'femtoscopy', 'inspire_id': str(ins), 'version': version,
         'hepdata_file': sub['data_file'], 'dv_index': int(dv),
         'hepdata_table_label': f"{label} ({sub['name']})",
         'collision_system': dict(system), 'centrality': cent,
         'particle_id': {'species': {'pi+pi+': 'pi+', 'pi-pi-': 'pi-'}.get(pair, 'pi+ + pi-')},
         'kinematic_range': kr, 'observable': observable, 'value_type': value_type,
         'pair_type': pair, 'frame': 'LCMS', 'pair_kT': pair_kT, 'fit': dict(fit),
         'dimensionality': dimensionality, 'notes': {'value': notes}}
    if azimuthal is not None:
        r['azimuthal'] = azimuthal
    return r


def check_header(t, dv, *needles):
    name = t['dependent_variables'][dv]['header']['name']
    quals = ' '.join(str(q.get('value')) for q in t['dependent_variables'][dv].get('qualifiers', []))
    text = (name + ' ' + quals).replace(' ', '')
    for n in needles:
        assert n.replace(' ', '') in text, (name, quals, n)
    return name


def nvals(t, dv=0):
    return len(t['dependent_variables'][dv]['values'])


# ── STAR ──────────────────────────────────────────────────────────────────

STAR_KR = {'y': {'min': -0.5, 'max': 0.5}, 'pT': {'min': 0.15, 'max': 0.8}}
STAR_KT4 = [0.15, 0.25, 0.35, 0.45, 0.60]


def star_664843():
    ins, subs, out = 664843, tables(664843), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.15, 'cross_terms': [],
           'coulomb': 'Bowler-Sinyukov, a 5 fm spherical Gaussian source',
           'q_range_note': 'not stated; the correlation functions are shown to |q| = 0.15 GeV (Fig. 4)'}
    kt4 = {'variable': 'kT', 'definition': 'scalar', 'bins': kbins(STAR_KT4)}
    s = subs['Table for Figure 20']
    t = load(ins, s['data_file'])
    assert [v['value'] for v in t['independent_variables'][0]['values']] == [0.244, 0.328, 0.418, 0.524]
    for dv, d in enumerate(t['dependent_variables']):
        cl = {q['name']: q['value'] for q in d['qualifiers']}['Centrality']
        comp = d['header']['name']
        vt = {'Rout': 'R_out', 'Rside': 'R_side', 'Rlong': 'R_long'}[comp]
        out.append(record(ins, s, dv, vt, AUAU, centrality([cl], STAR_CENT, STAR_ETA), 'pi+-pi+-', kt4, fit,
                          STAR_KR, f'STAR pion {comp} vs m_T, {cl}',
                          'STAR PRC 71 044906 Fig. 20: pi+pi+ and pi-pi- combined, k_T = (|p1T|+|p2T|)/2 bins '
                          '0.15-0.25-0.35-0.45-0.60 GeV (<m_T> 0.244 ... 0.524), Bowler-Sinyukov, R_os = 0.'))
    s = subs['Table for Figure 14']
    t = load(ins, s['data_file'])
    kt8 = {'variable': 'kT', 'definition': 'scalar',
           'bins': kbins([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60])}
    assert nvals(t) == 8
    for dv, d in enumerate(t['dependent_variables']):
        m = re.match(r'(Rout|Rside|Rlong) \((pi[+-]pi[+-])\)', d['header']['name'])
        if not m:
            continue
        vt = {'Rout': 'R_out', 'Rside': 'R_side', 'Rlong': 'R_long'}[m.group(1)]
        pair = m.group(2)
        out.append(record(ins, s, dv, vt, AUAU, centrality(['0-5%'], STAR_CENT, STAR_ETA), pair, kt8, fit,
                          STAR_KR, f'STAR {pair} {m.group(1)} vs m_T, 0-5%',
                          'STAR PRC 71 044906 Fig. 14: each charge, 0-5%, k_T bins 0.15-0.20 ... 0.45-0.50, '
                          '0.50-0.60 GeV (the bins of ALICE PLB 696 328 Table 9), Bowler-Sinyukov, R_os = 0.'))
    return 'star_femtoscopy_pion_radii_AuAu_200gev_ins664843.yaml', out


def star_635102():
    ins, subs, out = 635102, tables(635102), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.15, 'cross_terms': ['out_side'],
           'coulomb': 'Coulomb weight on the fraction lambda of the pairs (spherical Gaussian source)',
           'q_range_note': 'not stated; STAR 1286656 fits to 0.15 GeV'}
    plane = {'eta': {'min': -1.0, 'max': 1.0}, 'pT': {'min': 0.15, 'max': 2.0}}
    comps = {'R_o^2': 'R2_out', 'R_s^2': 'R2_side', 'R_l^2': 'R2_long', 'R_{os}^2': 'R2_out_side'}
    note = ('STAR PRL 93 012301: pi+- combined, |y| < 0.5; R^2 relative to the second-order plane (TPC tracks), '
            'corrected for the plane resolution and the bin width in every q bin; R_os in the fit; lambda fixed '
            'to its azimuthal average (as STAR 664843).')
    # Fig. 1: 12 angles of 15 deg, k_T 0.15-0.6
    s = subs['Figure 1']
    t = load(ins, s['data_file'])
    ang = [v['value'] for v in t['independent_variables'][0]['values']]
    assert ang == list(range(0, 180, 15))
    abins = [{'min': (a - 7.5) * PI / 180, 'max': (a + 7.5) * PI / 180} for a in ang]
    for dv, d in enumerate(t['dependent_variables']):
        comp = re.search(r'R_\{?[a-z]+\}?\^2', d['header']['name']).group(0)
        cl = {q['name']: q['value'] for q in d['qualifiers']}['Dataset']
        az = {'harmonic': 2, 'quantity': 'R2', 'angle_bins': abins, 'lambda': 'phi_average', 'plane': plane}
        out.append(record(ins, s, dv, comps[comp], AUAU, centrality([cl], STAR_CENT, STAR_ETA), 'pi+-pi+-',
                          {'variable': 'kT', 'min': 0.15, 'max': 0.6}, fit, STAR_KR,
                          f'STAR {comp} vs Phi - Psi_2, {cl}', note + ' Fig. 1: k_T 0.15-0.6 GeV.',
                          dimensionality='differential_phi', azimuthal=az, observable='azimuthal_hbt'))
    # Fig. 2: 4 angles of 45 deg, 20-30%, four k_T bins
    s = subs['Figure 2']
    t = load(ins, s['data_file'])
    assert [v['value'] for v in t['independent_variables'][0]['values']] == [0, 45, 90, 135]
    abins = [{'min': (a - 22.5) * PI / 180, 'max': (a + 22.5) * PI / 180} for a in (0, 45, 90, 135)]
    for dv, d in enumerate(t['dependent_variables']):
        comp = re.search(r'R_\{?[a-z]+\}?\^2', d['header']['name']).group(0)
        ds = {q['name']: q['value'] for q in d['qualifiers']}['Dataset']
        lo, hi = [float(x) for x in re.findall(r'[\d.]+', ds)]
        az = {'harmonic': 2, 'quantity': 'R2', 'angle_bins': abins, 'lambda': 'phi_average', 'plane': plane}
        out.append(record(ins, s, dv, comps[comp], AUAU, centrality(['20-30%'], STAR_CENT, STAR_ETA), 'pi+-pi+-',
                          {'variable': 'kT', 'min': lo, 'max': hi}, fit, STAR_KR,
                          f'STAR {comp} vs Phi - Psi_2, 20-30%, {lo}<k_T<{hi}', note + ' Fig. 2.',
                          dimensionality='differential_phi', azimuthal=az, observable='azimuthal_hbt'))
    # Fig. 3: Fourier coefficients vs N_part
    s = subs['Figure 3']
    t = load(ins, s['data_file'])
    assert [v['value'] for v in t['independent_variables'][0]['values']] == [351, 295, 236, 167, 73]
    cls = ['0-5%', '5-10%', '10-20%', '20-30%', '30-80%']
    for dv, d in enumerate(t['dependent_variables']):
        name = d['header']['name']
        ds = {q['name']: q['value'] for q in d['qualifiers']}['Dataset']
        lo, hi = [float(x) for x in re.findall(r'(\d\.\d+)', ds)]
        m0 = re.match(r'\$R_\{([a-z]+),0\}\^2\$', name)
        m2 = re.match(r'\$R_\{([a-z]+),2\}\^2/R_\{([a-z]+),0\}\^2\$', name)
        cmap = {'o': 'out', 's': 'side', 'l': 'long', 'os': 'out_side'}
        if m0:
            vt, az = f'R2_{cmap[m0.group(1)]}', {'harmonic': 2, 'quantity': 'R2_0'}
        else:
            vt = f'R2_{cmap[m2.group(1)]}'
            az = {'harmonic': 2, 'quantity': 'ratio', 'denominator': cmap[m2.group(2)], 'scale': 1.0}
        az.update(lambda_='phi_average', plane=plane)
        az['lambda'] = az.pop('lambda_')
        out.append(record(ins, s, dv, vt, AUAU, centrality(cls, STAR_CENT, STAR_ETA), 'pi+-pi+-',
                          {'variable': 'kT', 'min': lo, 'max': hi}, fit, STAR_KR,
                          f'STAR {name} vs N_part, {lo}<k_T<{hi}',
                          note + ' Fig. 3: R^2_{mu,0} and R^2_{mu,2}/R^2_{nu,0} (R^2_{mu,n} = <R^2_mu cos n Phi>, '
                          'sin for os); classes of N_part 351, 295, 236, 167, 73.',
                          dimensionality='integrated', azimuthal=az, observable='azimuthal_hbt'))
    return 'star_femtoscopy_azimuthal_hbt_AuAu_200gev_ins635102.yaml', out


# STAR 1286656: the beam energy scan; each energy's figures (Fig. 8's labels
# read '7 GeV' for 7.7), the azimuthal analysis at mid-rapidity (HHLW) and
# in three windows (global fit), as (label, energy, Fig. N.2, Fig. N + 1)
STAR_BES = (('7', 7.7, 'Figure 12.2', 'Figure 13'), ('11.5', 11.5, 'Figure 14.2', 'Figure 15'),
            ('19.6', 19.6, 'Figure 16.2', 'Figure 17'), ('27', 27.0, 'Figure 18.2', 'Figure 19'),
            ('39', 39.0, 'Figure 20.2', 'Figure 21'), ('62.4', 62.4, 'Figure 22.2', 'Figure 23'),
            ('200', 200.0, 'Figure 24.2', 'Figure 25'))


def star_1286656():
    """One file per energy: Fig. 8 (radii vs <m_T>), the HHLW Fourier
    coefficients at mid-rapidity (Figs. 12.2 ... 24.2) and the global-fit
    coefficients at forward and backward rapidity (Figs. 13 ... 25)."""
    ins, subs, files = 1286656, tables(1286656), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.15, 'cross_terms': ['out_long', 'out_side'],
           'coulomb': 'Bowler-Sinyukov, a 5 fm spherical source'}
    kt4 = {'variable': 'kT', 'definition': 'vector', 'bins': kbins(STAR_KT4)}
    plane = {'eta': {'min': -1.0, 'max': 1.0}, 'pT': {'min': 0.15, 'max': 2.0}}
    fit_az = dict(fit, cross_terms=['out_long', 'out_side'])
    kt_az = {'variable': 'kT', 'definition': 'vector', 'min': 0.15, 'max': 0.6}
    cmap = {'o': 'out', 's': 'side', 'l': 'long', 'os': 'out_side', 'ol': 'out_long'}
    t8 = load(ins, subs['Figure 8']['data_file'])
    assert [v['value'] for v in t8['independent_variables'][0]['values']] == [0.260902, 0.326568, 0.415655, 0.521936]
    for lab, energy, fig_mid, fig_y in STAR_BES:
        out = []
        auau = dict(AUAU, energy_gev=energy)
        ename = f'{energy:g} GeV'
        s = subs['Figure 8']
        for dv, d in enumerate(t8['dependent_variables']):
            m = re.match(r'\$R_([osl])\$ \(fm\) ' + re.escape(lab) + r' GeV (\d+-\d+%) centrality', d['header']['name'])
            if not m:
                continue
            vt = {'o': 'R_out', 's': 'R_side', 'l': 'R_long'}[m.group(1)]
            cl = m.group(2)
            out.append(record(ins, s, dv, vt, auau, centrality([cl], STAR_CENT, STAR_ETA), 'pi+-pi+-', kt4, fit,
                              STAR_KR, f'STAR pion {vt} vs <m_T>, {ename}, {cl}',
                              f'STAR PRC 92 014904 Fig. 8 ({ename}): pi+- combined, |y| < 0.5, k_T = |pT1+pT2|/2 '
                              'bins 0.15-0.25-0.35-0.45-0.6 GeV, Bowler-Sinyukov with R_os and R_ol free, fit range '
                              '0.15 GeV (0.18 as a variation).'))
        assert len(out) == 3 * (7 if energy < 15 else 8), (energy, len(out))
        # mid-rapidity: the HHLW coefficients vs N_part
        s = subs[fig_mid]
        assert f'in {lab if lab != "7" else "7.7"} GeV' in s['description'], (fig_mid, s['description'][:200])
        t = load(ins, s['data_file'])
        assert nvals(t) == 5
        cls = ['0-5%', '5-10%', '10-20%', '20-30%', '30-40%']
        for dv, d in enumerate(t['dependent_variables']):
            name = d['header']['name']
            if not name.startswith('HHLW'):
                continue
            m0 = re.match(r'HHLW \$R_\{([a-z]+),0\}\^2 \(fm\^2\)\$', name)
            m2 = re.match(r'HHLW \$R_\{([a-z]+),2\}\^2/R_\{([a-z]+),0\}\^2\$', name)
            if m0 and m0.group(1) in ('o', 's', 'l'):
                vt, az = f'R2_{cmap[m0.group(1)]}', {'harmonic': 2, 'quantity': 'R2_0'}
            elif m2:
                vt = f'R2_{cmap[m2.group(1)]}'
                az = {'harmonic': 2, 'quantity': 'ratio', 'denominator': cmap[m2.group(2)], 'scale': 1.0}
            else:
                continue                      # R_os,0, R_ol,0 and R_ol,2 (fm^2): zero by symmetry at |y| < 0.5
            assert all(v.get('value') not in ('', None) for v in d['values']), (fig_mid, name)
            az.update({'lambda': 'phi_average', 'plane': plane})
            out.append(record(ins, s, dv, vt, auau, centrality(cls, STAR_CENT, STAR_ETA), 'pi+-pi+-', kt_az, fit_az,
                              STAR_KR, f'STAR {name} vs N_part, {ename}',
                              f'STAR PRC 92 014904 Fig. {fig_mid.split()[1].split(".")[0]} ({ename}, |y| < 0.5, k_T '
                              '0.15-0.6 GeV, <k_T> 0.31): Fourier coefficients of R^2 relative to the second-order '
                              'plane (TPC tracks, |eta| < 1), the HHLW correction (resolution and 45 deg bins) of each '
                              'q bin; lambda as for the integrated fit (STAR 664843).',
                              dimensionality='integrated', azimuthal=az, observable='azimuthal_hbt'))
        # forward and backward rapidity: the global-fit coefficients vs N_part (5-10% ... 30-40%; the
        # 0-5% fits did not converge).  Mid-rapidity repeats Fig. N.2's global fit: the HHLW results stand.
        s = subs[fig_y]
        t = load(ins, s['data_file'])
        assert nvals(t) == 4 and 'global fit' in s['description'], fig_y
        cls4 = ['5-10%', '10-20%', '20-30%', '30-40%']
        for dv, d in enumerate(t['dependent_variables']):
            name = d['header']['name']
            mw = re.match(r'(-?[\d.]+) < y < (-?[\d.]+): (.*)$', name)
            ylo, yhi, qn = float(mw.group(1)), float(mw.group(2)), mw.group(3)
            if (ylo, yhi) == (-0.5, 0.5):
                continue
            assert (ylo, yhi) in ((0.5, 1.0), (-1.0, -0.5)), name
            m0 = re.match(r'\$R_\{([a-z]+),0\}\^2 \(fm\^2\)\$', qn)
            m2 = re.match(r'\$R_\{([a-z]+),2\}\^2/R_\{([a-z]+),0\}\^2\$', qn)
            mn = re.match(r'\$R_\{(ol),2\}\^2 \(fm\^2\)\$', qn)
            if m0 and m0.group(1) in ('o', 's', 'l', 'ol'):
                vt, az = f'R2_{cmap[m0.group(1)]}', {'harmonic': 2, 'quantity': 'R2_0'}
            elif m2:
                vt = f'R2_{cmap[m2.group(1)]}'
                az = {'harmonic': 2, 'quantity': 'ratio', 'denominator': cmap[m2.group(2)], 'scale': 1.0}
            elif mn:
                vt, az = 'R2_out_long', {'harmonic': 2, 'quantity': 'R2_n', 'scale': 1.0}
            else:
                continue                      # R_os,0 (fm^2): zero by symmetry in any window
            rows = [j for j, v in enumerate(d['values']) if v.get('value') not in ('', None)]
            az.update({'lambda': 'phi_average', 'plane': plane})
            win = 'forward' if ylo > 0 else 'backward'
            r = record(ins, s, dv, vt, auau, centrality([cls4[j] for j in rows], STAR_CENT, STAR_ETA), 'pi+-pi+-',
                       kt_az, fit_az, {'y': {'min': ylo, 'max': yhi}, 'pT': {'min': 0.15, 'max': 0.8}},
                       f'STAR {qn} vs N_part, {ylo:g} < y < {yhi:g}, {ename}',
                       f'STAR PRC 92 014904 Fig. {fig_y.split()[1]} ({ename}, {win} rapidity {ylo:g} < y < {yhi:g}, '
                       'k_T 0.15-0.6 GeV, <k_T> 0.31): Fourier coefficients of R^2 relative to the second-order '
                       'plane (TPC tracks, |eta| < 1) from one global fit to the four 45 deg angular bins (the '
                       "correction for the resolution and bin width in the fit); R^2_ol = <x~_out x~_long> is "
                       'positive forward, negative backward, zero at mid-rapidity and in boost-invariant models '
                       '(the paper, Sec. III B).  0-5% not converged; classes 5-10 ... 30-40% (Fig. 26 repeats '
                       'the 10-20 and 30-40% R^2_ol,0).  The model fits each angle (as HHLW); the paper finds '
                       'R^2_l,2 differs between the two methods.',
                       dimensionality='integrated', azimuthal=az, observable='azimuthal_hbt')
            if rows != list(range(4)):
                r['table_rows'] = rows
            out.append(r)
        files.append((f'star_femtoscopy_pion_radii_beam_energy_scan_AuAu_{energy:g}gev_ins1286656.yaml', out))
    return files


# ── PHENIX ────────────────────────────────────────────────────────────────

PHENIX_KR = {'eta': {'min': -0.35, 'max': 0.35}, 'pT': {'min': 0.2, 'max': 2.0}}


def phenix_642225():
    ins, subs, out = 642225, tables(642225), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.15, 'cross_terms': [],
           'coulomb': 'core-halo (Bowler-Sinyukov)', 'q_range_note': 'not stated (fits over the measured range); '
           'the curation uses 0.15 GeV, as STAR'}
    note = ('PHENIX PRL 93 152302: the core-halo (Sinyukov) fit columns; |eta| < 0.35, 0.2 < p < 2.0 GeV; no '
            'cross terms.  HEPData figures {a} (pi+pi+) and {b} (pi-pi-) are the paper\'s Fig. {f} left and right.')
    for fig, pair in (('Figure 3a', 'pi+pi+'), ('Figure 3b', 'pi-pi-')):
        s = subs[fig]
        t = load(ins, s['data_file'])
        bins = [(v['low'], v['high']) for v in t['independent_variables'][0]['values']]
        assert bins[0] == (0.2, 0.3) and bins[-1] == (1.0, 2.0)
        for dv, d in enumerate(t['dependent_variables']):
            name = d['header']['name']
            if 'Sinyukov' not in name or 'lambda' in name:
                continue
            vt = ('R_out_over_R_side' if '/' in name else
                  {'side': 'R_side', 'out': 'R_out', 'long': 'R_long'}[re.search(r'R_\{(\w+)\}', name).group(1)])
            out.append(record(ins, s, dv, vt, AUAU, centrality(['0-30%'], PHENIX_CENT, PHENIX_ETA), pair,
                              {'variable': 'kT', 'bins': [{'min': a, 'max': b} for a, b in bins]}, fit, PHENIX_KR,
                              f'PHENIX {pair} {vt} vs k_T, 0-30%',
                              note.format(a='3a', b='3b', f=2) + ' k_T dependence at 0-30%.'))
    for fig, pair in (('Figure 4a', 'pi+pi+'), ('Figure 4b', 'pi-pi-')):
        s = subs[fig]
        t = load(ins, s['data_file'])
        cls = [f"{int(v['low'])}-{int(v['high'])}%" for v in t['independent_variables'][0]['values']]
        assert cls[0] == '0-5%' and cls[-1] == '65-92%'
        for dv, d in enumerate(t['dependent_variables']):
            name = d['header']['name']
            if 'Sinyukov' not in name or 'lambda' in name:
                continue
            vt = ('R_out_over_R_side' if '/' in name else
                  {'side': 'R_side', 'out': 'R_out', 'long': 'R_long'}[re.search(r'R_\{(\w+)\}', name).group(1)])
            out.append(record(ins, s, dv, vt, AUAU, centrality(cls, PHENIX_CENT, PHENIX_ETA), pair,
                              {'variable': 'kT', 'min': 0.2, 'max': 2.0}, fit, PHENIX_KR,
                              f'PHENIX {pair} {vt} vs centrality, 0.2<k_T<2.0',
                              note.format(a='4a', b='4b', f=3) + ' Centrality dependence at 0.2 < k_T < 2.0 GeV '
                              '(<k_T> 0.45).', dimensionality='integrated'))
    return 'phenix_femtoscopy_pion_radii_AuAu_200gev_ins642225.yaml', out


def phenix_1362210():
    ins, subs, out = 1362210, tables(1362210), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.15, 'cross_terms': ['out_side'],
           'coulomb': 'Coulomb on the fraction lambda (core-halo)',
           'q_range_note': 'not stated (varied, a few percent); the curation uses 0.15 GeV'}
    kr = {'eta': {'min': -0.35, 'max': 0.35}, 'pT': {'min': 0.2, 'max': 2.0}}
    plane = {'eta': {'min': 1.0, 'max': 2.8}, 'pT': {'min': 0.0, 'max': 100.0}}
    for fig, pair in (('Figure 3a', 'pi+pi+'), ('Figure 3b', 'pi-pi-')):
        s = subs[fig]
        t = load(ins, s['data_file'])
        pts = [v['value'] for v in t['independent_variables'][0]['values']]
        for dv, d in enumerate(t['dependent_variables']):
            name = d['header']['name']
            if 'lambda' in name:
                continue
            vt = {'s': 'R_side', 'o': 'R_out', 'l': 'R_long'}[re.search(r'R_([sol])', name).group(1)]
            cl = {q['name']: q['value'] for q in d['qualifiers']}['Centrality [%]'] + '%'
            n = sum(1 for v in d['values'] if v.get('value') not in ('-', '', None))
            out.append(record(ins, s, dv, vt, AUAU, centrality([cl], PHENIX_CENT, PHENIX_ETA), pair,
                              {'variable': 'mT', 'points': pts[:n]}, fit, kr,
                              f'PHENIX {pair} {vt} vs <m_T>, {cl}',
                              'PHENIX PRC 92 034914 Fig. 3: each charge, |eta| < 0.35, R_os in the fit; the k_T bin '
                              'edges are not given, the points at their <m_T>.'))
    note_az = ('PHENIX PRC 92 034914: charged pions, R^2 relative to the second-order plane (RXN, 1 < |eta| < '
               '2.8), A(q) and B(q) corrected for the resolution (model-independent correction); lambda fixed to '
               'its average over the angle bins.')
    s = subs['Figure 9']
    t = load(ins, s['data_file'])
    xs = [v['value'] for v in t['independent_variables'][0]['values']]
    assert len(xs) == 4
    abins = [{'min': k * PI / 4 - PI / 8, 'max': k * PI / 4 + PI / 8} for k in range(4)]
    cmap = {'l': 'R2_long', 'o': 'R2_out', 's': 'R2_side', 'os': 'R2_out_side'}
    for dv, d in enumerate(t['dependent_variables']):
        q = {qq['name']: qq['value'] for qq in d['qualifiers']}
        comp = re.search(r'R_\{?([a-z]+)\}?\^2', d['header']['name']).group(1)
        lo, hi = [float(x) for x in q['$k_T$ [Gev/$c$]'].split('-')]
        cl = q['Centrality [%]'] + '%'
        az = {'harmonic': 2, 'quantity': 'R2', 'angle_bins': abins, 'lambda': 'phi_average', 'plane': plane}
        out.append(record(ins, s, dv, cmap[comp], AUAU, centrality([cl], PHENIX_CENT, PHENIX_ETA), 'pi+-pi+-',
                          {'variable': 'kT', 'min': lo, 'max': hi}, fit, kr,
                          f'PHENIX pion R^2_{comp} vs phi - Psi_2, {cl}, {lo}<k_T<{hi}', note_az + ' Fig. 9.',
                          dimensionality='differential_phi', azimuthal=az, observable='azimuthal_hbt'))
    s = subs['Figure 12a']
    t = load(ins, s['data_file'])
    assert [v['value'] for v in t['independent_variables'][0]['values']] == [0.3, 0.38, 0.47, 0.57, 0.7, 0.93]
    kt6 = {'variable': 'kT', 'bins': kbins([0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.5])}
    for dv, d in enumerate(t['dependent_variables']):
        name = d['header']['name']
        m = re.match(r'\$(-?)2R_\{([a-z]+),2\}\^2/R_\{([a-z]+),0\}\^2\$', name)
        cmap2 = {'o': 'out', 's': 'side', 'os': 'out_side'}
        cl = {qq['name']: qq['value'] for qq in d['qualifiers']}['Centrality [%]'] + '%'
        az = {'harmonic': 2, 'quantity': 'ratio', 'denominator': cmap2[m.group(3)],
              'scale': -2.0 if m.group(1) else 2.0, 'lambda': 'phi_average', 'plane': plane}
        out.append(record(ins, s, dv, f'R2_{cmap2[m.group(2)]}', AUAU, centrality([cl], PHENIX_CENT, PHENIX_ETA),
                          'pi+-pi+-', kt6, fit, kr, f'PHENIX pion {name} vs m_T, {cl}',
                          note_az + ' Fig. 12a: the k_T bins of Fig. 9 (0.2-0.3-0.4-0.5-0.6-0.8-1.5 GeV) at their '
                          'm_T.', azimuthal=az, observable='azimuthal_hbt'))
    return 'phenix_femtoscopy_pion_radii_azimuthal_AuAu_200gev_ins1362210.yaml', out


def phenix_1279634():
    ins, subs, out = 1279634, tables(1279634), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.15, 'cross_terms': ['out_side'],
           'coulomb': 'Coulomb on the fraction lambda (core-halo)',
           'q_range_note': 'not stated; the curation uses 0.15 GeV'}
    kr = {'eta': {'min': -0.35, 'max': 0.35}, 'pT': {'min': 0.2, 'max': 2.0}}
    plane = {'eta': {'min': 1.0, 'max': 2.8}, 'pT': {'min': 0.0, 'max': 100.0}}
    note = ('PHENIX PRL 112 222301: charged pions, |eta| < 0.35; R^2 relative to the second- and third-order '
            'planes (RXN, 1 < |eta| < 2.8), A and B corrected for the resolution; lambda fixed to its average.')
    cmap = {'s': 'R2_side', 'o': 'R2_out', 'l': 'R2_long', 'os': 'R2_out_side'}
    for fig, n in (('Figure 1a', 2), ('Figure 1b', 3)):
        s = subs[fig]
        t = load(ins, s['data_file'])
        xb = [(v['low'], v['high']) for v in t['independent_variables'][0]['values']]
        assert len(xb) == 8
        # bins of phi - Psi_n as tabulated (rad); the n = 3 period is 2 pi / 3
        abins = [{'min': a, 'max': b} for a, b in xb]
        for dv, d in enumerate(t['dependent_variables']):
            comp = re.search(r'R_\{([a-z]+)\}', d['header']['name']).group(1)
            cl = {q['name']: q['value'] for q in d['qualifiers']}['Centrality']
            az = {'harmonic': n, 'quantity': 'R2', 'angle_bins': abins, 'lambda': 'phi_average', 'plane': plane}
            out.append(record(ins, s, dv, cmap[comp], AUAU, centrality([cl], PHENIX_CENT, PHENIX_ETA), 'pi+-pi+-',
                              {'variable': 'kT', 'min': 0.2, 'max': 2.0}, fit, kr,
                              f'PHENIX pion R^2_{comp} vs phi - Psi_{n}, {cl}', note + f' Fig. 1 (Psi_{n}): '
                              '0.2 < k_T < 2.0 GeV (<k_T> 0.53), 8 angle bins.',
                              dimensionality='differential_phi', azimuthal=az, observable='azimuthal_hbt'))
    s = subs['Figure 3']
    t = load(ins, s['data_file'])
    kb = [(v['low'], v['high']) for v in t['independent_variables'][0]['values']]
    for dv, d in enumerate(t['dependent_variables']):
        m = re.match(r'\$R\^\{2\}_\{([a-z]+),3\}/R\^\{2\}_\{([a-z]+),0\}\$', d['header']['name'])
        cl = {q['name']: q['value'] for q in d['qualifiers']}['Centrality']
        cm = {'s': 'side', 'o': 'out'}
        az = {'harmonic': 3, 'quantity': 'ratio', 'denominator': cm[m.group(2)], 'scale': 1.0,
              'lambda': 'phi_average', 'plane': plane}
        out.append(record(ins, s, dv, f'R2_{cm[m.group(1)]}', AUAU, centrality([cl], PHENIX_CENT, PHENIX_ETA),
                          'pi+-pi+-', {'variable': 'kT', 'bins': [{'min': a, 'max': b} for a, b in kb]}, fit, kr,
                          f'PHENIX pion R^2_{m.group(1)},3/R^2_{m.group(2)},0 vs k_T, {cl}',
                          note + ' Fig. 3: third-order amplitudes vs k_T.', azimuthal=az, observable='azimuthal_hbt'))
    return 'phenix_femtoscopy_azimuthal_hbt_psi2_psi3_AuAu_200gev_ins1279634.yaml', out


LEVY_PHENIX = {'function': 'levy_1d', 'q_min': 0.015, 'q_max': 0.3,
               'coulomb': 'Sinyukov-Bowler for a Levy source; times N (1 + eps Q)',
               'q_range_note': 'chosen per m_T bin by a stability criterion (not stated); the curation uses '
                               '0.015-0.3 GeV, the range of the paper\'s example fit at m_T 0.34 GeV '
                               '(HEPData of 1624209, figure 3a)'}


def phenix_levy():
    out_files = []
    ins, subs, out = 1624209, tables(1624209), []
    kr = {'eta': {'min': -0.35, 'max': 0.35}, 'pT': {'min': 0.16, 'max': 2.0}}
    for fig, vt in (('Figure 5', 'levy_R'), ('Figure 6', 'levy_alpha')):
        s = subs[fig]
        t = load(ins, s['data_file'])
        pts = [v['value'] for v in t['independent_variables'][0]['values']]
        for dv, d in enumerate(t['dependent_variables']):
            pair = {'$\\pi^{-}\\pi^{-}$': 'pi-pi-', '$\\pi^{+}\\pi^{+}$': 'pi+pi+'}[
                {q['name']: q['value'] for q in d['qualifiers']}['pair']]
            assert len(d['values']) == len(pts)
            out.append(record(ins, s, dv, vt, AUAU, centrality(['0-30%'], PHENIX_CENT, PHENIX_ETA), pair,
                              {'variable': 'mT', 'points': pts}, LEVY_PHENIX, kr,
                              f'PHENIX {pair} Levy {vt[5:]} vs <m_T>, 0-30%',
                              'PHENIX PRC 97 064911: 1D Levy fits in Q = |q_LCMS|, each charge, 0-30%, fine m_T '
                              'bins at their <m_T> (the header of figure 5 reads R-hat; the caption and the '
                              'paper: the Levy scale R).', observable='levy_parameters'))
    out_files.append(('phenix_femtoscopy_levy_AuAu_200gev_ins1624209.yaml', out))
    ins, subs, out = 2806798, tables(2806798), []
    cls = {'a': '0-10%', 'b': '10-20%', 'c': '20-30%', 'd': '30-40%', 'e': '40-50%', 'f': '50-60%'}
    for fig, vt in (('Figure 2', 'levy_R'), ('Figure 3', 'levy_alpha')):
        for k, cl in cls.items():
            s = subs[fig + k]
            assert cl.replace('%', '') in s['description'].replace(' ', ''), (s['name'], s['description'])
            t = load(ins, s['data_file'])
            pts = [v['value'] for v in t['independent_variables'][0]['values']]
            out.append(record(ins, s, 0, vt, AUAU, centrality([cl], PHENIX_CENT, PHENIX_ETA), 'pi+-pi+-',
                              {'variable': 'mT', 'points': pts}, LEVY_PHENIX, kr,
                              f'PHENIX pion Levy {vt[5:]} vs m_T, {cl}',
                              'PHENIX arXiv:2407.08586: 1D Levy fits in Q = |q_LCMS|, pi+pi+ and pi-pi- together, '
                              'Coulomb averaged over q_inv; m_T bins at their m_T.', observable='levy_parameters'))
    out_files.append(('phenix_femtoscopy_levy_centrality_AuAu_200gev_ins2806798.yaml', out))
    return out_files


# ── ALICE ─────────────────────────────────────────────────────────────────

ALICE_KT7 = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def alice_881884():
    ins, subs, out = 881884, tables(881884), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.3, 'cross_terms': [],
           'coulomb': 'Bowler-Sinyukov, a spherical source of the mean of the three radii'}
    s = subs['Table 8']
    t = load(ins, s['data_file'])
    assert nvals(t) == 7
    kr = {'eta': {'min': -0.8, 'max': 0.8}, 'pT': {'min': 0.14, 'max': 2.0}}
    for dv, d in enumerate(t['dependent_variables']):
        proj = {q['name']: q['value'] for q in d['qualifiers']}['PROJECTION']
        vt = {'OUT': 'R_out', 'SIDE': 'R_side', 'LONG': 'R_long'}[proj]
        out.append(record(ins, s, dv, vt, PBPB276, centrality(['0-5%'], ALICE_CENT, ALICE_ETA), 'pi+-pi+-',
                          {'variable': 'kT', 'bins': kbins(ALICE_KT7)}, fit, kr, f'ALICE pion {vt} vs k_T, 0-5%',
                          'ALICE PLB 696 328: pi+pi+ and pi-pi- averaged, |eta| < 0.8, k_T bins 0.2-0.3 ... 0.8-1.0 '
                          'GeV, Bowler-Sinyukov, R_ol set to zero, fit range 0-0.3 GeV (0.5 as a variation); '
                          'single-particle pT range not stated (that of ALICE 1384807).'))
    return 'alice_femtoscopy_pion_radii_central_PbPb_2760gev_ins881884.yaml', out


def alice_1384807():
    ins, subs, out = 1384807, tables(1384807), []
    fit = {'function': 'gaussian_3d', 'q_max': 0.25, 'cross_terms': [],
           'coulomb': 'Bowler-Sinyukov, the Coulomb radius the 1D R_inv',
           'q_range_note': 'varied with multiplicity and k_T (not stated); the curation uses 0.25 GeV, the '
                           'normalization range'}
    kr = {'eta': {'min': -0.8, 'max': 0.8}, 'pT': {'min': 0.14, 'max': 2.0}}
    for tab, vt in (('Table 1', 'R_out'), ('Table 2', 'R_side'), ('Table 3', 'R_long'), ('Table 4', 'R_out_over_R_side')):
        s = subs[tab]
        t = load(ins, s['data_file'])
        assert nvals(t) == 7
        for dv, d in enumerate(t['dependent_variables']):
            cl = re.search(r'(\d+-\d+%)', d['header']['name']).group(1)
            out.append(record(ins, s, dv, vt, PBPB276, centrality([cl], ALICE_CENT, ALICE_ETA), 'pi+-pi+-',
                              {'variable': 'kT', 'bins': kbins(ALICE_KT7)}, fit, kr, f'ALICE pion {vt} vs k_T, {cl}',
                              'ALICE PRC 93 024905: pi+pi+ and pi-pi- (two field polarities averaged), 0.14 < pT < '
                              '2.0, |eta| < 0.8, k_T bins 0.2-0.3 ... 0.8-1.0 GeV, Bowler-Sinyukov without cross '
                              'terms.'))
    return 'alice_femtoscopy_pion_radii_centrality_PbPb_2760gev_ins1384807.yaml', out


def alice_azimuthal():
    files = []
    kts = [(0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.7)]
    cls = ['0-5%', '5-10%', '10-20%', '20-30%', '30-40%', '40-50%']
    kr = {'eta': {'min': -0.8, 'max': 0.8}, 'pT': {'min': 0.15, 'max': 1.5}}
    plane = {'eta': {'min': 0.0, 'max': 0.8}, 'pT': {'min': 0.2, 'max': 2.0}}
    fit = {'function': 'gaussian_3d', 'q_max': 0.25, 'cross_terms': ['out_long', 'out_side', 'side_long'],
           'coulomb': 'Bowler-Sinyukov', 'q_range_note': 'not stated; the curation uses 0.25 GeV (ALICE 1384807)'}
    cm = {'out': 'out', 'side': 'side', 'long': 'long', 'os': 'out_side'}
    # Psi_2 (1512303): Tables 21-32 R^2_{mu,0}; 37-52 relative amplitudes; in groups of four k_T ranges
    ins, subs, out = 1512303, tables(1512303), []
    for k in range(21, 53):
        if 33 <= k <= 36:
            continue                                   # R^2_{os,0}: zero by symmetry, not curated
        s = subs[f'Table {k}']
        t = load(ins, s['data_file'])
        name = t['dependent_variables'][0]['header']['name']
        assert [v['value'] for v in t['independent_variables'][0]['values']] == [2.5, 7.5, 15.0, 25.0, 35.0, 45.0]
        lo, hi = kts[(k - 21) % 4]
        m0 = re.match(r'\$R_\{(out|side|long),0\}\^\{2\}\$', name)
        m2 = re.match(r'\$R_\{\\mathrm (out|side|long|os),2\}\^2/R_\{\\mathrm (side|long),0\}\^2\$', name)
        if m0:
            vt, az = f'R2_{m0.group(1)}', {'harmonic': 2, 'quantity': 'R2_0'}
        else:
            vt = f'R2_{cm[m2.group(1)]}'
            az = {'harmonic': 2, 'quantity': 'ratio', 'denominator': m2.group(2), 'scale': 1.0}
        az.update({'lambda': 'free', 'plane': plane})
        out.append(record(ins, s, 0, vt, PBPB276, centrality(cls, ALICE_CENT, ALICE_ETA), 'pi+-pi+-',
                          {'variable': 'kT', 'min': lo, 'max': hi}, fit, kr,
                          f'ALICE pion {name} vs centrality, {lo}<k_T<{hi}',
                          'ALICE PRL 118 222301: radii relative to the second-order plane (pairs in one TPC half, '
                          'the plane from the other), 0.15 < pT < 1.5, |eta| < 0.8; R_os, R_ol, R_sl and lambda '
                          'free; amplitudes corrected for the plane resolution.  The table\'s k_T qualifier is '
                          'empty; the paper\'s four ranges in order.',
                          dimensionality='integrated', azimuthal=az, observable='azimuthal_hbt'))
    files.append(('alice_femtoscopy_azimuthal_hbt_psi2_PbPb_2760gev_ins1512303.yaml', out))
    # Psi_3 (1664538): Tables 13-28 R^2_{mu,3} (fm^2), 29-40 relative amplitudes
    ins, subs, out = 1664538, tables(1664538), []
    for k in range(13, 41):
        s = subs[f'Table {k}']
        t = load(ins, s['data_file'])
        d = t['dependent_variables'][0]
        name = d['header']['name']
        q = {qq['name']: qq['value'] for qq in d['qualifiers']}
        lo, hi = [float(x) for x in q['$k_{\\mathrm{T}}$'].split('-')]
        m3 = re.match(r'\$\{R\}\^\{2\}_\{(out|side|long|os),3\}\$', name)
        mr = re.match(r'\$\{R\}\^\{2\}_\{(out|side|long|os),3\}/\{R\}\^\{2\}_\{(side|long|out),0\}\$', name)
        if m3:
            vt, az = f'R2_{cm[m3.group(1)]}', {'harmonic': 3, 'quantity': 'R2_n', 'scale': 1.0}
        elif mr:
            vt = f'R2_{cm[mr.group(1)]}'
            az = {'harmonic': 3, 'quantity': 'ratio', 'denominator': mr.group(2), 'scale': 1.0}
        else:
            raise AssertionError(name)
        az.update({'lambda': 'free', 'plane': plane})
        assert len(d['values']) == 6
        xs = [float(v['value']) for v in t['independent_variables'][0]['values']]
        assert all(0 <= x - c < 3.0 for x, c in zip(xs, (2.5, 7.5, 15, 25, 35, 45))), xs
        out.append(record(ins, s, 0, vt, PBPB276, centrality(cls, ALICE_CENT, ALICE_ETA), 'pi+-pi+-',
                          {'variable': 'kT', 'min': lo, 'max': hi}, fit, kr,
                          f'ALICE pion {name} vs centrality, {lo}<k_T<{hi}',
                          'ALICE PLB 785 320: radii relative to the third-order plane (pairs in one TPC half, the '
                          'plane from the other), as ALICE PRL 118 222301; amplitudes corrected for the plane '
                          'resolution (0.6-0.7).  The table\'s centrality abscissae are offset for display: the '
                          'classes 0-5 ... 40-50%.', dimensionality='integrated', azimuthal=az,
                          observable='azimuthal_hbt'))
        out[-1]['hepdata_corrections'] = {
            'centrality': 'the abscissae are the class centres 2.5, 7.5, ... 45 offset for display by up to '
                          '+1.4 per k_T range (the paper\'s Fig. 3); the classes 0-5, 5-10, 10-20, ... 40-50%'}
    files.append(('alice_femtoscopy_azimuthal_hbt_psi3_PbPb_2760gev_ins1664538.yaml', out))
    return files


def cms_2670243():
    ins, subs, out = 2670243, tables(2670243), []
    fit = {'function': 'levy_1d', 'q_min': 0.025, 'q_max': 0.3,
           'coulomb': 'Bowler-Sinyukov; times N (1 + eps q), a long-range background divided out',
           'q_range_note': 'set per class and K_T (q_min 0.024-0.067, q_max 0.12-0.55 GeV, not tabulated); the '
                           'curation uses 0.025-0.3 GeV'}
    kr = {'eta': {'min': -0.95, 'max': 0.95}, 'pT': {'min': 0.5, 'max': 100.0}}
    for tab, vt in (('Table 4', 'levy_R'), ('Table 9', 'levy_alpha')):
        s = subs[tab]
        t = load(ins, s['data_file'])
        mb = [(v['low'], v['high']) for v in t['independent_variables'][0]['values']]
        assert len(mb) == 24 and mb[0] == (0.52, 0.57)
        for dv, d in enumerate(t['dependent_variables']):
            cc = {q['name']: q['value'] for q in d['qualifiers']}['Centrality, charge']
            cl, ch = [x.strip() for x in cc.split(',')]
            pair = {'$h^{-}h^{-}$': 'pi-pi-', '$h^{+}h^{+}$': 'pi+pi+'}[ch]
            out.append(record(ins, s, dv, vt, PBPB502, centrality([cl], CMS_CENT, CMS_ETA), pair,
                              {'variable': 'mT', 'bins': [{'min': a, 'max': b} for a, b in mb]}, fit, kr,
                              f'CMS {ch} Levy {vt[5:]} vs m_T, {cl}',
                              'CMS arXiv:2306.11574: unidentified like-sign hadrons with the pion mass, pT > 0.5, '
                              '|eta| < 0.95, 1D Levy fits in |q_LCMS|; m_T bins (0.05 GeV to 1.5, then 0.1); the '
                              'model\'s like-sign pions stand for the hadron pairs.', observable='levy_parameters'))
    return 'cms_femtoscopy_levy_PbPb_5020gev_ins2670243.yaml', out


def main():
    files = [star_664843(), star_635102()] + star_1286656() + [phenix_642225(), phenix_1362210(), phenix_1279634()]
    files += phenix_levy()
    files += [alice_881884(), alice_1384807()]
    files += alice_azimuthal()
    files += [cms_2670243()]
    os.makedirs(OUT, exist_ok=True)
    from analysis.dispatcher import resolve
    total = 0
    for name, docs in files:
        for d in docs:
            resolve(d)                                   # every record dispatches
        with open(os.path.join(OUT, name), 'w') as f:
            yaml.safe_dump_all(docs, f, sort_keys=False, width=120, allow_unicode=True)
        total += len(docs)
        print(f'{name}: {len(docs)} records')
    print(f'{total} records')


if __name__ == '__main__':
    main()
