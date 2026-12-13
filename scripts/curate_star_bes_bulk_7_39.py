#!/usr/bin/env python3
"""Curate STAR's identified-hadron bulk properties at 7.7-39 GeV, INSPIRE 1510593.

L. Adamczyk et al. (STAR), "Bulk properties of the medium produced in
relativistic heavy-ion collisions from the Beam Energy Scan program",
PRC 96, 044904 (2017), arXiv:1701.07065.

From the paper:
- pi+-, K+-, p, pbar at |y| < 0.1 in nine RefMult classes (charged
  particles |eta| < 0.5), 0-5% ... 70-80%, Au+Au at 7.7, 11.5, 19.6, 27
  and 39 GeV;
- pions corrected for weak-decay feed-down (K0S, Lambda), muons and
  detector background; protons corrected for knock-out background but
  INCLUSIVE: the feed-down from Lambda, Sigma, Xi is kept (18-29% of p and
  37-50% of pbar in THERMUS, Sec. VI);
- dN/dy and <pT> from the spectra extrapolated to all pT with fits
  (Bose-Einstein, mT-exponential, double exponential);
- errors: statistical and systematic.

Records (public):
- spectra (Figs. 12-16): each table joins the TPC dE/dx range (0.05 GeV/c
  bins) and the TOF range (0.1 GeV/c), overlapping at low pT: one record
  per class and range (table_rows), empty points left out;
- dN/dy (Fig. 17), tabulated as dN/dy / (0.5 <N_part>) (Glauber): one
  record per class, value_scale = 2/<N_part> with the <N_part> of the
  table's own axis multiplying it back (an exact inverse; the errors
  exclude the <N_part> uncertainty, as the caption says);
- <pT> (Fig. 18);
- particle ratios (Figs. 19-20: pi-/pi+, K-/K+, pbar/p, K-/pi-, K+/pi+,
  pbar/pi-, p/pi+), linked to the dN/dy records (their systematic errors
  partly cancel in the published ratios).
Classes from the <N_part> axes (Table 2: the axes round to it).  Not
curated: Table 2 itself, the 0-5% excitation functions (Figs. 21-24, the
same values), <mT> - m (Fig. 22), the thermal and blast-wave fits and
freeze-out parameters (Figs. 25-38).  The ten old drafts (energy 0) are
removed from the staging collection with --staged-old.

Run from the repository root:
    python scripts/curate_star_bes_bulk_7_39.py [--staged-old FILE]
"""
import argparse
import glob
import os

import yaml

RAW = glob.glob('hepdata_raw/records/ins1510593/HEPData-ins1510593-v*-yaml')[0]
VERSION = int(RAW.rsplit('-v', 1)[1].split('-')[0])
CITE = 'L. Adamczyk et al. (STAR), PRC 96, 044904 (2017), arXiv:1701.07065'
CLASSES = ['0-5%', '5-10%', '10-20%', '20-30%', '30-40%', '40-50%', '50-60%', '60-70%', '70-80%']
REFMULT = {'estimator': {'name': 'RefMult', 'observable': 'Nch', 'detector': 'TPC'},
           'eta': [{'min': -0.5, 'max': 0.5}]}
ENERGIES = {'7': (7.7, 12), '11': (11.5, 13), '19': (19.6, 14), '27': (27.0, 15), '39': (39.0, 16)}
STEM = {'piplus': 'pi+', 'piminus': 'pi-', 'kplus': 'K+', 'kminus': 'K-', 'proton': 'p', 'pbar': 'pbar'}
QUAL = {'pi+': 'pi+', 'pi-': 'pi-', 'ka+': 'K+', 'ka-': 'K-', 'proton': 'p', 'pbar': 'pbar'}
Y = {'min': -0.1, 'max': 0.1}
ALL_PT = {'min': 0.0, 'max': 100.0}
FEED = {'pi+': 'corrected for weak-decay feed-down and muons', 'pi-': 'corrected for weak-decay feed-down and muons',
        'K+': '', 'K-': '', 'p': 'inclusive (weak-decay feed-down from Lambda, Sigma, Xi kept)',
        'pbar': 'inclusive (weak-decay feed-down from Lambda-bar, Sigma-bar, Xi-bar kept)'}
DATA = {'spectra': 'data/particle_spectra/star_particle_spectra_bulk_properties_AuAu_7.7_39gev_ins1510593.yaml',
        'yields': 'data/particle_yields/star_particle_yields_bulk_properties_AuAu_7.7_39gev_ins1510593.yaml',
        'mean_pT': 'data/mean_pT/star_mean_pT_bulk_properties_AuAu_7.7_39gev_ins1510593.yaml',
        'ratios': 'data/observable_ratios/star_observable_ratios_bulk_properties_AuAu_7.7_39gev_ins1510593.yaml'}


def load(hf):
    return yaml.safe_load(open(os.path.join(RAW, hf)))


def base(otype, hf, i, label, e, classes, sp):
    return {'observable_type': otype, 'inspire_id': '1510593', 'version': VERSION, 'hepdata_file': hf,
            'dv_index': i, 'hepdata_table_label': label,
            'collision_system': {'energy_gev': e, 'reaction': 'AU AU --> X'},
            'centrality': {'classes': classes, **REFMULT}, 'particle_id': {'species': sp}}


def note(text):
    return {'value': f'{CITE}. {text} Errors: statistical and systematic.'}


def feed(sp):
    return f' {FEED[sp][0].upper()}{FEED[sp][1:]}.' if FEED[sp] else ''


def classes_of(npart, table2):
    """Classes of a <N_part> axis: Table 2's rounded values, in order."""
    assert len(npart) == 9 and all(abs(a - b) <= 1.0 for a, b in zip(npart, table2)), (npart, table2)
    return list(CLASSES)


def spectra(docs):
    for tag, (e, fig) in ENERGIES.items():
        for stem, sp in STEM.items():
            hf = f'fig{fig}_{stem}.yaml'
            t = load(hf)
            iv = t['independent_variables'][0]['values']
            lows = [float(v['low']) for v in iv]
            breaks = [0] + [j for j in range(1, len(iv)) if lows[j] < lows[j - 1]] + [len(iv)]
            assert len(breaks) == 3, (hf, breaks)                    # TPC, then TOF
            for i, dv in enumerate(t['dependent_variables']):
                cls = dv['qualifiers'][0]['value'].split()[-1]
                assert cls == CLASSES[i], (hf, cls)
                for k, det in enumerate(('TPC dE/dx', 'TOF')):
                    rows = [j for j in range(breaks[k], breaks[k + 1])
                            if isinstance(dv['values'][j]['value'], (int, float))]
                    if not rows:
                        continue
                    edges = [(float(iv[j]['low']), float(iv[j]['high'])) for j in rows]
                    contiguous = all(abs(a[1] - b[0]) < 1e-9 for a, b in zip(edges[:-1], edges[1:]))
                    pt = {'min': edges[0][0], 'max': edges[-1][1]}
                    if contiguous:
                        pt['bins'] = [edges[0][0]] + [b for _, b in edges]
                    else:
                        pt['bin_ranges'] = [list(b) for b in edges]
                    d = base('particle_spectra', hf, i, f"{dv['header']['name']} {sp} {cls} {e} GeV ({det})",
                             e, [cls], sp)
                    d.update({'kinematic_range': {'y': dict(Y), 'pT': pt}, 'table_rows': rows,
                              'observable': 'invariant_yield', 'value_type': 'invariant_yield',
                              'hepdata_corrections': {'pT': "HEPData's qualifier named p_T holds the species and "
                                                            "class (e.g. 'pi+ 0-5%'); the pT bins are the "
                                                            "independent variable"},
                              'notes': note(f'1/(2 pi pT) d2N/(dpT dy) of {sp}, |y| < 0.1, {cls}, {e} GeV; the '
                                            f'{det} pT range of the table (it joins the TPC and TOF ranges, '
                                            f'overlapping at low pT), empty points left out.{feed(sp)}')})
                    docs['spectra'].append(d)


def yields_meanpt_ratios(docs):
    table2 = {d['qualifiers'][0]['value'].split()[0]: [float(v['value']) for v in d['values']]
              for d in load('table2.yaml')['dependent_variables']}
    loc = {}                                                         # (e, sp) -> doc index of the 0-5% dN/dy
    for tag, (e, _fig) in ENERGIES.items():
        t2 = table2[f'{e:g}']
        hf = f'fig17_{tag}GeV.yaml'                                  # dN/dy / (0.5 N_part)
        t = load(hf)
        npart = [float(v['value']) for v in t['independent_variables'][0]['values']]
        classes = classes_of(npart, t2)
        for i, dv in enumerate(t['dependent_variables']):
            q = {x['name']: x['value'] for x in dv['qualifiers']}
            assert q['energy'] == f'{e:g} GeV' or q['energy'] == f'{int(e)} GeV', (hf, q)
            sp = QUAL[q['particle type']]
            for j, (cls, n) in enumerate(zip(classes, npart)):
                d = base('particle_yields', hf, i, f'dN/dy/(0.5 N_part) {sp} {cls} {e} GeV', e, [cls], sp)
                d.update({'kinematic_range': {'y': dict(Y), 'pT': dict(ALL_PT)}, 'table_rows': [j],
                          'observable': 'dN_dy', 'value_type': 'dN_dy', 'value_scale': round(2.0 / n, 10),
                          'notes': note(f'dN/dy of {sp}, |y| < 0.1, {cls}, {e} GeV, extrapolated to all pT with '
                                        f'fits; tabulated divided by 0.5 <N_part> = 0.5 x {n} (Glauber), '
                                        f'multiplied back by value_scale = 2/<N_part>; the errors exclude the '
                                        f'<N_part> uncertainty (caption).{feed(sp)}')})
                if j == 0:
                    loc[(e, sp)] = len(docs['yields'])
                docs['yields'].append(d)
        hf = f'fig18_{tag}GeV.yaml'                                  # <pT>
        t = load(hf)
        assert [float(v['value']) for v in t['independent_variables'][0]['values']] == npart, hf
        for i, dv in enumerate(t['dependent_variables']):
            sp = QUAL[{x['name']: x['value'] for x in dv['qualifiers']}['particle type']]
            d = base('mean_pT', hf, i, f'<pT> {sp} {e} GeV', e, list(classes), sp)
            d.update({'kinematic_range': {'y': dict(Y), 'pT': dict(ALL_PT)}, 'observable': 'mean_pT',
                      'value_type': 'mean_pT',
                      'notes': note(f'<pT> of {sp}, |y| < 0.1, {e} GeV, extrapolated to all pT with fits; classes '
                                    f'from the <N_part> axis (Table 2).{feed(sp)}')})
            docs['mean_pT'].append(d)
        for fig in ('fig19', 'fig20'):                               # particle ratios
            hf = f'{fig}_{tag}GeV.yaml'
            t = load(hf)
            assert [float(v['value']) for v in t['independent_variables'][0]['values']] == npart, hf
            for i, dv in enumerate(t['dependent_variables']):
                name = dv['header']['name']
                num, den = (QUAL.get(s, s) for s in name.replace('proton', 'proton').split('/'))
                num, den = QUAL.get(num, num), QUAL.get(den, den)
                assert num in FEED and den in FEED, (hf, name)
                d = {'observable_type': 'observable_ratios', 'inspire_id': '1510593', 'version': VERSION,
                     'hepdata_file': hf, 'dv_index': i, 'hepdata_table_label': f'{name} {e} GeV',
                     'collision_system': {'energy_gev': e, 'reaction': 'AU AU --> X'},
                     'centrality': {'classes': list(classes), **REFMULT},
                     'kinematic_range': {'y': dict(Y), 'pT': dict(ALL_PT)},
                     'observable': 'dN_dy', 'value_type': name, 'ratio_type': 'particle_ratio',
                     'numerator': num, 'denominator': den, 'numerator_particle': num, 'denominator_particle': den,
                     'numerator_system': 'Au+Au', 'denominator_system': 'Au+Au',
                     'numerator_record': f"{DATA['yields']}#{loc[(e, num)]}",
                     'denominator_record': f"{DATA['yields']}#{loc[(e, den)]}",
                     'notes': note(f'{num}/{den} of the dN/dy at |y| < 0.1, {e} GeV, vs centrality (the <N_part> '
                                   f'axis); systematic errors partly cancel.{feed(num)}{feed(den)}')}
                docs['ratios'].append(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--staged-old', help='staging file of the old drafts (energy 0), removed')
    a = ap.parse_args()
    docs = {k: [] for k in DATA}
    spectra(docs)
    yields_meanpt_ratios(docs)
    for k, out in DATA.items():
        with open(out, 'w') as fh:
            yaml.safe_dump_all(docs[k], fh, sort_keys=False, default_flow_style=False, width=120)
        print(f'{out}: {len(docs[k])} records')
    if a.staged_old and os.path.exists(a.staged_old):
        old = [d for d in yaml.safe_load_all(open(a.staged_old)) if d]
        assert old and all(str(d.get('inspire_id')) == '1510593' for d in old), a.staged_old
        os.remove(a.staged_old)
        print(f'removed {a.staged_old} ({len(old)} old drafts)')


if __name__ == '__main__':
    main()
