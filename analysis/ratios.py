"""Ratios of observables between two simulation sets (scripts/compute_ratios.py).

An observable_ratios record names its numerator and denominator records
(`numerator_record`, `denominator_record`: repository-relative or absolute
paths, optionally "#<document index>").  Each side is computed by the
ordinary pipeline on its own simulation set -- two design points of one
package (e.g. Ru-like and Zr-like nuclear parameters), two different
packages (e.g. Xe+Xe over Pb+Pb), or one set for a ratio within one system
(a class over a reference class, mid over forward rapidity) -- and the
ratio gets a joint block jackknife: replicate k removes block k from both
samples.  For independent samples this is an ordinary jackknife of a
function of two means; for samples whose events are paired (common random
numbers, same event order, or the same events) it also captures their
correlation.

A record of ratio_type system_combination (`combination: mean`) is no
ratio: it is one observable over two collision systems combined (STAR's
"Ru+Ru and Zr+Zr combined"), the mean of its two linked records, each
computed on its own system's simulation set, with the same joint jackknife
(joint_jackknife's `mean` rows).  The mean of the two systems' values
stands for the measurement on the pooled events: equal for a mean over
events of equal size samples, and to second order in the difference
between the systems for a ratio of correlators.

Within one system (ratio_type centrality_ratio / rapidity_ratio) a ratio
may fix the denominator's class (`denominator_class`: ATLAS O+O spectra in
each class over 70-80%) and normalize each side's spectrum by its
pT-integrated yield (`side_normalization`, side_normalized), so that the
ratio compares shapes.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import yaml

from analysis.dispatcher import axis_bins, resolve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def collection_base(record_file):
    """Directory that relative links of a record resolve against: the parent of
    the records root holding it (<base>/data/<type>/<file>); this repository for
    its own records, the collection's directory for records kept elsewhere."""
    if not record_file:
        return ROOT
    p = os.path.abspath(record_file)
    return os.path.dirname(os.path.dirname(os.path.dirname(p)))


_DOCS = {}


def _record_docs(full):
    """The documents of a record file, parsed once per (path, mtime, size):
    the 642 links of ATLAS 3170344's ratios point into two 240-document files
    (re-parsing each per link took over ten minutes)."""
    from analysis.dispatcher import yaml_load_all
    st = os.stat(full)
    key = (full, st.st_mtime_ns, st.st_size)
    if key not in _DOCS:
        if len(_DOCS) >= 64:
            _DOCS.clear()
        with open(full) as fh:
            docs = list(yaml_load_all(fh))
        for d in docs:
            if d is not None:
                d['_record_file'] = full        # resolves a relative value_table
        _DOCS[key] = docs
    return _DOCS[key]


def resolve_link(link, base=None):
    """(absolute path, document index, document) of a ratio link; raises ValueError.

    Relative links ("data/<type>/<file>[#<doc>]") resolve against `base`
    (collection_base of the ratio record), default this repository.  The
    document is a copy (the parsed file is cached)."""
    path, _, idx = str(link).partition('#')
    full = path if os.path.isabs(path) else os.path.join(base or ROOT, path)
    if not os.path.isfile(full):
        raise ValueError(f'no record file {path}')
    docs = _record_docs(os.path.abspath(full))
    if idx:
        i = int(idx)
        if i >= len(docs) or docs[i] is None:
            raise ValueError(f'{path} has no document {i}')
        return full, i, copy.deepcopy(docs[i])
    real = [i for i, d in enumerate(docs) if d is not None]
    if len(real) != 1:
        raise ValueError(f'{path} holds {len(real)} documents; link one with "#<index>"')
    return full, real[0], copy.deepcopy(docs[real[0]])


def side_record(doc, ratio, classes=None):
    """The record to compute for one side of `ratio`; raises ValueError if it cannot be.

    The side is computed at the ratio's centrality classes (at_ratio_classes;
    `classes` instead, for a denominator at the ratio's denominator_class)
    and, when differential, in the ratio's bins (at_ratio_bins).

    A detector-level side (efficiency_corrected: false) is computed as the
    corresponding corrected quantity when the ratio declares
    efficiency_cancels: true -- the efficiency cancels in the measured ratio.
    """
    doc = copy.deepcopy(doc)
    if doc.get('efficiency_corrected') is False:
        if not ratio.get('efficiency_cancels'):
            raise ValueError('detector-level side and the ratio does not declare efficiency_cancels')
        del doc['efficiency_corrected']
    at_ratio_classes(doc, ratio, classes)
    at_ratio_bins(doc, ratio)
    resolve(doc)                       # raises with the reason when not dispatchable
    if ratio.get('side_normalization'):
        normalization_weights(doc, ratio['side_normalization'])     # raises when it cannot be
    return doc


def side_classes(ratio, side):
    """The centrality classes a side is computed at: the ratio's, or for the
    denominator of a ratio to a reference class its `denominator_class`."""
    if side == 'den' and ratio.get('denominator_class'):
        return [str(ratio['denominator_class'])]
    return None


def denominator_key(key, ratio):
    """The denominator label key paired with numerator key `key` ('<compute
    key> [<var> <lo>-<hi>] <class>'): the same, at the denominator_class."""
    if not ratio.get('denominator_class'):
        return key
    parts = str(key).split()
    return ' '.join(parts[:-1] + [str(ratio['denominator_class'])])


def normalization_weights(doc, norm):
    """Weights w_b of a spectrum side's pT bins for its pT-integrated yield,
    n = sum_b w_b Y_b over the bins inside `norm` {'pT': {min, max}}; 0
    outside.  An invariant yield Y_b = N_b / (2 pi pT_c dpT dX) (the
    pipeline's form, pT_c the bin centre) gives w_b = pT_c dpT = (hi^2 -
    lo^2)/2, exactly the count per unit X up to 2 pi; d2N/(dpT dX) gives
    w_b = dpT.  A bin across a limit of the range raises ValueError."""
    from analysis.dispatcher import extract_differential_bins
    if doc.get('observable_type') != 'particle_spectra':
        raise ValueError(f"side_normalization needs particle_spectra sides, not {doc.get('observable_type')}")
    var, bins, _ = extract_differential_bins(doc)
    if var != 'pT' or not bins:
        raise ValueError('side_normalization needs a pT-binned spectrum side')
    rng = (norm or {}).get('pT') or {}
    lo_n, hi_n = float(rng.get('min', 0.0)), float(rng.get('max', np.inf))
    form = doc.get('value_type') or 'invariant_yield'
    if form not in ('invariant_yield', 'dN_dpT_dy', 'd2N_dpT_dy'):
        raise ValueError(f'side_normalization of a spectrum in the form {form}')
    w = []
    for lo, hi in bins:
        inside, outside = lo >= lo_n - 1e-9 and hi <= hi_n + 1e-9, hi <= lo_n + 1e-9 or lo >= hi_n - 1e-9
        if not (inside or outside):
            raise ValueError(f'pT bin {lo:g}-{hi:g} straddles the side_normalization range [{lo_n:g}, {hi_n:g}]')
        w.append(0.0 if outside else (0.5 * (hi * hi - lo * lo) if form == 'invariant_yield' else hi - lo))
    w = np.array(w)
    if not w.any():
        raise ValueError(f'no pT bin of the side inside the side_normalization range [{lo_n:g}, {hi_n:g}]')
    return w


def side_normalized(full, rep, w):
    """A side's spectrum over its pT-integrated yield, in the full sample and
    in every jackknife replicate (each replicate by its own integral): full
    (n_bins,), rep (n_bins, n_blocks) -> the same shapes."""
    full, rep, w = np.asarray(full, float), np.asarray(rep, float), np.asarray(w, float)
    # only the bins of the integral: one outside it may be undefined (NaN
    # beyond the model's pT range), and 0 x NaN is NaN
    use = w != 0
    with np.errstate(divide='ignore', invalid='ignore'):
        return full / (w[use] @ full[use]), rep / (w[use] @ rep[use])[None, :]


def at_ratio_classes(doc, ratio, classes=None):
    """Compute a side at the ratio's centrality classes, or at `classes`
    (a denominator at the ratio's denominator_class), in place.

    The ratio record states the classes of the measured ratio, and the two
    sides' own tables may be binned otherwise (ALICE 1666817: v3{2} ratio in
    2% classes, the 5.02 TeV v3{2} in 1% classes).  Class-specific fields of
    the side follow: table_rows (rows of the side's own table) is dropped,
    actual_classes is kept for classes the side lists and refused otherwise,
    a point-valued centrality is refused, and combined_from must tile the
    new classes (cent_combine raises otherwise).
    """
    want = list(classes or (ratio.get('centrality') or {}).get('classes') or [])
    cent = doc.get('centrality')
    if not want or not isinstance(cent, dict) or list(cent.get('classes') or []) == want:
        return doc
    have = list(cent.get('classes') or [])
    if cent.get('points') is not None:
        raise ValueError('side with point-valued centrality at classes it does not list')
    if cent.get('actual_classes'):
        missing = [c for c in want if c not in have]
        if missing:
            raise ValueError(f'side with actual_classes lacks the ratio classes {missing}')
        cent['actual_classes'] = [cent['actual_classes'][have.index(c)] for c in want]
    cent['classes'] = want
    doc.pop('table_rows', None)
    from analysis.cent_combine import combination_plan
    combination_plan(cent)             # raises when the sub-classes do not tile the classes
    return doc


BINNING_KEYS = ('bins', 'bin_ranges', 'points', 'point_window')


def differential_var(doc):
    """'pT' or 'eta' for a differential record, else None: the dispatcher's
    reading (dimensionality, or the bins of spectra and per-eta yields,
    which carry no dimensionality)."""
    from analysis.dispatcher import extract_differential_bins
    var, bins, _ = extract_differential_bins(doc)
    return var if var and len(bins) > 1 else None


def at_ratio_bins(doc, ratio):
    """Compute a differential side in the ratio's bins (in place).

    A ratio vs pT (or eta) states its bins in kinematic_range; the sides'
    tables may be binned otherwise (ALICE 1666817: v3{2} ratio in 9 bins,
    the 5.02 TeV v3{2}(pT) in 21).  Only the binning keys are replaced: the
    side's min/max stay (they may define the reference acceptance) and must
    contain the ratio's bins.  table_rows of the side is dropped.
    """
    var = differential_var(doc)
    raxis = ((ratio.get('kinematic_range') or {}).get(var) or {}) if var else {}
    want = axis_bins(raxis)
    axis = (doc.get('kinematic_range') or {}).get(var)
    if not want or not isinstance(axis, dict) or axis_bins(axis) == want:
        return doc
    lo, hi = axis.get('min'), axis.get('max')
    if (lo is not None and min(b[0] for b in want) < float(lo) - 1e-9) or \
            (hi is not None and max(b[1] for b in want) > float(hi) + 1e-9):
        raise ValueError(f'ratio {var} bins {want[0]}..{want[-1]} outside the side acceptance [{lo}, {hi}]')
    for k in BINNING_KEYS:
        axis.pop(k, None)
        if k in raxis:
            axis[k] = copy.deepcopy(raxis[k])
    doc.pop('table_rows', None)
    return doc


def bin_label(var, lo, hi):
    """The differential part of a pipeline label (run_pipeline: '<var> <lo>-<hi>')."""
    return f'{var} {lo:.2f}-{hi:.2f}'


def label_key(label):
    """The part of a pipeline label that identifies the quantity, without its record tag."""
    return str(label).split(' [')[0].strip()


def empty_ratio_errors(num, den, num_empty, den_empty, mean=None):
    """(errors, undefined) of ratios with an empty side (run_pipeline's
    empty_error, 0 for points with particles), which the replicates do not
    show: an empty numerator over a denominator with particles is 0 (or
    nearly) with the error e_n / |d|; a ratio over an empty denominator is
    undefined.  mean: rows that are the mean of the sides (0.5 e of each)."""
    n, d = np.asarray(num, float), np.asarray(den, float)
    en, ed = np.asarray(num_empty, float), np.asarray(den_empty, float)
    m = np.zeros(n.shape, bool) if mean is None else np.asarray(mean, bool)
    undefined = ~m & (ed > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        e = np.where(m, 0.5 * np.hypot(en, ed), np.where(en > 0, en / np.abs(d), 0.0))
    return np.where(undefined | ~np.isfinite(e), 0.0, e), undefined


def joint_jackknife(num_full, num_rep, den_full, den_rep, mean=None):
    """Ratio of the full-sample estimates, errors and covariance from paired
    delete-one-block replicates (no bias correction, as in run_pipeline).

    num_full, den_full: (n,) full-sample estimates; num_rep, den_rep:
    (n_blocks, n) replicates with block k removed.  Both sides must use the
    same number of blocks.  mean: (n,) bool, the rows that are the mean of
    the two sides instead of their ratio (system_combination records).
    """
    num_rep, den_rep = np.atleast_2d(num_rep), np.atleast_2d(den_rep)
    if num_rep.shape != den_rep.shape:
        raise ValueError(f'replicate shapes differ: {num_rep.shape} vs {den_rep.shape}')
    nf, df = np.asarray(num_full, float), np.asarray(den_full, float)
    m = np.zeros(nf.shape, bool) if mean is None else np.asarray(mean, bool)
    with np.errstate(divide='ignore', invalid='ignore'):
        r_hat = np.where(m, 0.5 * (nf + df), nf / df)
        r_i = np.where(m, 0.5 * (num_rep + den_rep), num_rep / den_rep)
    nb = r_i.shape[0]
    with np.errstate(invalid='ignore'):            # a side without particles: NaN, kept
        mean = r_i.mean(axis=0)
        diff = r_i - mean
        cov = (nb - 1) / nb * diff.T @ diff
    return r_hat, np.sqrt(np.maximum(np.diag(cov), 0)), cov
