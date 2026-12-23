"""Points that rest on events outside their centrality class.

A Poisson-fluctuated class gives every event a weight, the probability to land
in the class, down to 1e-10 or 1e-250 for events far from its edges.  They do
not matter in an average that the class's own events define.  But a ratio of
sums over particles or tuples (every v_n, <pT>, a covariance over a yield) in
a bin that none of the class's events fills, at pT above what a steep spectrum
reaches, is then the value of an event that is not in the class: -0.107 +-
0.007 for v_4{Psi_22} at 5-6 GeV in 20-60% of a Pb+Pb row of steep spectra.
Such a point is undefined.

Rule, for every estimator: an event belongs to the class if its probability
to be in it (the class weight without importance weights) is at least
MIN_MEMBERSHIP of the largest in the class; a point that is undefined on those
events alone is undefined.  The value of a point that they define is still the
average over all events with their weights: the rule changes no value.  In a
jackknife replicate it says which points the deleted block held up
(jk_undefined).  Until December 2026 only the scalar-product v_n had such a
floor (observables_2d.MIN_POI_EVENTS); 370-930 points of 61,300 per row came
from outside the class in the rows of the Pb-Pb EoS + structure campaign with
the steepest spectra.  An estimator therefore has to return NaN, never 0, for
a class or bin without the particles it averages over.  A yield or a spectrum
of 0 is a value (its error: pipeline_dispatch.spectra_empty_error).

tests/test_class_members.py.
"""
import numpy as np

MIN_MEMBERSHIP = 0.1


def members(w, raw):
    """The class weights w of the events that belong to the class, 0 for the
    others, scaled to the sum of w (the cores' minimum of two events counts
    the class, not the bin).  raw: the weights without importance weights.
    Both (n_events,), or (n_events, k) for the k cells of a combined class,
    each with its own largest probability."""
    w, raw = np.asarray(w, dtype=float), np.asarray(raw, dtype=float)
    keep = (raw > 0) & (raw >= MIN_MEMBERSHIP * raw.max(axis=0, initial=0.0))
    m, r = np.where(keep, w, 0.0), np.where(keep, raw, 0.0)

    def ratio(a, b):
        s = b.sum(axis=0)
        return np.where(s > 0, a.sum(axis=0) / np.where(s > 0, s, 1.0), 1.0)
    return m * np.maximum(ratio(w, m), ratio(raw, r))


def class_values(core_fn, data, w, raw, check=True):
    """core_fn(data, w), NaN where the events of the class alone leave the
    point undefined.  check=False: core_fn(data, w) (full_sample_values)."""
    vals = np.atleast_1d(core_fn(data, w))
    if not check:
        return vals
    own = np.atleast_1d(core_fn(data, members(w, raw)))
    return np.where(np.isfinite(own), vals, np.nan)


def full_sample_values(core_fn, data, w, raw, half):
    """(class_values, whether the jackknife replicates need the check).

    half: (n_events,) bool, each jackknife block whole in one half.  They do
    not when each half of the class's events defines every point that the
    class defines: a replicate, the sample without one block, holds one of
    the halves.  That saves a second evaluation per replicate for all but the
    sparse records."""
    m = members(w, raw)
    own = np.isfinite(np.atleast_1d(core_fn(data, m)))
    vals = np.where(own, np.atleast_1d(core_fn(data, w)), np.nan)
    h = np.asarray(half, dtype=bool)
    for side in (h, ~h):
        s = np.where(side if m.ndim == 1 else side[:, None], m, 0.0)
        if (own & ~np.isfinite(np.atleast_1d(core_fn(data, s)))).any():
            return vals, True
    return vals, False
