"""Pipeline dispatch: maps registered keys to core functions + data prep.

Separate module to avoid circular imports between dispatcher.py
(which observables_2d.py imports) and observables_2d.py (which
contains core functions).
"""

import numpy as np

from analysis.observables_2d import (
    compute_pT_fluct,
    _core_vn8_single,
    _core_vn6_single,
    compute_dET_deta,
    compute_vn2_sp,
    compute_vn2_ep,
    compute_vn2_ep_diff_eta,
    compute_vn2_ep_diff_pT,
    compute_vn3_ep,
    _core_vn2_sp_diff,
    compute_vn2_sp_diff_means, _core_vn2_sp_diff_means,
    compute_vn2_single_per_cent_bin,
    compute_vn2_single_mor,
    compute_vn2_subevent_per_cent,
    compute_vn2_gap_poi,
    _core_vn4_gap,
    _core_vn2_gap_diff_pT_all_bins,
    _core_vn2_gap_diff_eta_all_bins,
    cut_qvectors,
    cut_qvectors_rapidity,
    sum_over_species_pt,
    _compute_dq0,
    _compute_dq0_cross,
    _compute_weighted_qvectors,
    _make_jacobian_list,
    compute_yield_dNch_deta,
    compute_yield_dNch_deta_per_eta,
    compute_v1_odd_sp_diff_eta,
    compute_spectra_invariant_yield,
    compute_mean_pt,
    compute_nac_mn,
)

from analysis.qvector import QGridData, _overlap_fractions, _pt_squared, _snap_searchsorted

PTCUTS = np.array([
    0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
    0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
    1., 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45,
    1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95,
    2., 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9,
    3., 3.2, 3.4, 3.6, 3.8, 4., 10.
], dtype=float)


# ── Species selection ──────────────────────────────────────────────
# Sim species indices: 0=pi+, 1=K+, 2=p, 3=Sigma, 4=Xi
# The sim stores only positively charged hadrons.  For experimental
# records that include both charges (e.g. "pi+ + pi-"), apply the
# charge factor below (charge-symmetry approximation at midrapidity).
# The mapping now lives in analysis.species.resolve_species so it is
# shared identically with the 3D (PDG-based) selection.
from analysis.species import (
    resolve_species, resolve_species_on_axis, charged_species_indices,
    is_charged, species_unavailable,
)  # noqa: E402,F401


def _get_species_selection(particle_id, qv=None):
    """Map particle_id dict to sim species indices and charge factor.

    When the container carries a PDG-labelled species axis (``pdg_ids``),
    exact charges are resolved (e.g. pi- is a separate index from pi+);
    otherwise the legacy positives-only charge-symmetry convention is used.

    Args:
        particle_id: dict like {'species': 'pi+ + pi-'} or None
        qv: optional QVectorData (or similar) carrying ``pdg_ids``

    Returns:
        (species_indices, charge_factor, found) where:
          species_indices: list of sim indices or None (meaning all species)
          charge_factor: float multiplier for charge symmetry
          found: True if species was found in mapping, False if fallback
    """
    if particle_id is None:
        return None, 1.0, False
    species_str = particle_id.get('species')
    if species_str is None:
        return None, 1.0, False
    pdg_ids = getattr(qv, 'pdg_ids', None) if qv is not None else None
    sim_indices, cf, found = resolve_species_on_axis(species_str, pdg_ids)
    if not found:
        import warnings
        warnings.warn(f"Species '{species_str}' not in sim data — returning zero yield")
        return [], 0.0, False
    return sim_indices, cf, True


def _find_pt_slice(pt_min, pt_max):
    lo = int(np.searchsorted(PTCUTS, pt_min, side='left'))
    hi = int(np.searchsorted(PTCUTS, min(pt_max, PTCUTS[-1]), side='right'))
    return lo, hi


def _compute_dq0_species(qv, jac, species_idx, charge_factor, pt_lo, pt_hi):
    """Σ w² for a selected species subset (container-aware)."""
    return _compute_dq0_cross_species(qv, jac, jac, species_idx, charge_factor, pt_lo, pt_hi)


def _compute_dq0_cross_species(qv, jac_a, jac_b, species_idx,
                               charge_factor, pt_lo, pt_hi):
    """Σ w_A w_B for a selected species subset (container-aware)."""
    from analysis.correlators import cell_sum
    a = _window_cells(qv, jac_a * jac_b, species_idx, pt_lo, pt_hi)
    return (cell_sum(qv.Qn[:, :, 0, :], a).real * charge_factor ** 2
            / (2.0 * qv.rap_max * np.asarray(qv.nsamples, dtype=float)) ** 2)


def _window_cells(qv, weights, species_idx, pt_lo, pt_hi):
    """(species, pT) weights kept for the species and cells of a window, else 0."""
    a = np.zeros(weights.shape)
    idx = slice(None) if species_idx is None else list(species_idx)
    a[idx, pt_lo:pt_hi] = weights[idx, pt_lo:pt_hi]
    return a


def _window_qn(qv, jac, species_idx, charge_factor, pt_lo, pt_hi):
    """Flow vectors (n_ev, n_harm) of a species subset in a window: cut_qvectors
    summed over the species and pT cells, without its copy of the container."""
    from analysis.correlators import flow_vector_sum
    q = flow_vector_sum(qv.Qn, _window_cells(qv, jac, species_idx, pt_lo, pt_hi))
    return q * (charge_factor / (2.0 * qv.rap_max * np.asarray(qv.nsamples, dtype=float)))[:, None]


def _charged_qn_and_dq0(qv, eta_lo, eta_hi, pt_lo, pt_hi):
    """Charged-hadron Q-vector and Σw² in an (η, pT) window."""
    Qn_cut, jac = cut_qvectors(qv, eta_lo, eta_hi)
    idx, cf = charged_species_indices(getattr(qv, 'pdg_ids', None))
    lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, pt_lo, pt_hi)
    Qn_pt = Qn_cut[:, idx, :, lo:hi].sum(axis=3)
    Qn = cf * Qn_pt.sum(axis=1)
    dQ0 = _compute_dq0_species(qv, jac, idx, cf, lo, hi)
    return Qn, dQ0, Qn_cut, jac, lo, hi


def _find_pt_slice_edges(edges, pt_min, pt_max):
    """Container-aware pT slicing (works for any sim pT grid).

    Equivalent to _find_pt_slice when edges == PTCUTS.  Both bounds get
    float-noise tolerance (cf. _snap_searchsorted in analysis.qvector):
    a query within 1e-9 above a grid edge snaps down (lo), within 1e-9
    below snaps up (hi) — otherwise repr noise (e.g. 2.9999999999999996
    for 3.0) silently drops a whole pT bin.
    """
    lo = int(_snap_searchsorted(np.asarray(edges), pt_min, pt_min)[0])
    qhi = min(pt_max, edges[-1])
    hi = int(np.searchsorted(edges, qhi, side='right'))
    if hi < len(edges) and 0.0 <= edges[hi] - qhi <= 1e-9:
        hi += 1
    return max(lo, 0), min(hi, len(edges) - 1)


def _grid_slices(grid, eta, pt):
    """Eta/pT slice pair for 3D grid prepares with float-noise tolerance.

    Same snapping as QGridData.acceptance (see analysis.qvector): record
    queries within 1e-9 of a grid edge snap to it, so repr noise never
    includes/excludes a whole cell.
    """
    ei = _snap_searchsorted(grid.eta_edges, eta[0], eta[1])
    pi_lo, pi_hi = _find_pt_slice_edges(grid.pt_edges, pt[0], pt[1])
    return slice(ei[0], ei[1]), slice(pi_lo, pi_hi)


def _window_sum(grid, arr, eta, pt, fractional=False):
    """Sum a per-cell array (n_events, n_axis, n_pt) over an eta-pT window, in
    double precision.  fractional (linear sums: E_T): cells cut by the
    window count by overlap (QGridData.window_weights: uniform in eta and in
    pT^2; on a rapidity-binned grid the window mapped per pT cell).
    Otherwise (pair terms that need unit weights: pT fluctuations) whole
    cells, by the snapped edges on eta grids (_grid_slices) or by centre on
    a rapidity-binned grid.  (Until November 2026 fractional sums on eta
    grids snapped too: an integrated <pT> at pT > 0.27 GeV on 0.2 GeV cells
    started at 0.4.)"""
    if getattr(grid, 'rapidity_binned', False) or fractional:
        return np.einsum('ijk,jk->i', arr, grid.window_weights(eta[0], eta[1], pt[0], pt[1],
                                                               fractional=fractional))
    se, sp_ = _grid_slices(grid, eta, pt)
    return arr[:, se, sp_].sum(axis=(1, 2), dtype=np.float64)


def _extract_subevent_eta(params):
    """Return (eta_min_A, eta_max_A, eta_min_B, eta_max_B) from params."""
    sr = params.get('subevent_ranges', {})
    if len(sr) >= 2:
        labels = sorted(sr.keys())
        eA = sr[labels[0]]['eta']
        eB = sr[labels[1]]['eta']
    else:
        sk = params.get('single_range', {})
        eA = sk.get('eta', (-1, 1))
        eB = eA
    return eA[0], eA[1], eB[0], eB[1]


# ── prepare_data functions ────────────────────────────────────────────

def prepare_vn2_single_2d(qv, params):
    """Returns {Qn, dQ0} for v_n{2} single-acceptance.

    Uses the container's species axis: the legacy positives-only Qns
    container sums π/K/p and applies charge symmetry ×2; the 13-species
    isobar container sums the exact charged set with no charge factor.
    """
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    pt = sk.get('pT', (0.1, 10))
    Qn, dQ0, _, _, _, _ = _charged_qn_and_dq0(
        qv, eta[0], eta[1], pt[0], pt[1])
    return {'Qn': Qn, 'dQ0': dQ0}


def prepare_vn2_gap_2d(qv, params):
    """Returns {Qn_A, Qn_B, dQ_cross} for v_n{2}ab."""
    sk = params.get('single_range', {})
    pt = sk.get('pT', (0.1, 10))
    eA0, eA1, eB0, eB1 = _extract_subevent_eta(params)
    idx, cf = charged_species_indices(getattr(qv, 'pdg_ids', None))
    lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, pt[0], pt[1])

    jac_A = _make_jacobian_list(qv.pt_centers, qv.masses, eA0, eA1)
    jac_B = _make_jacobian_list(qv.pt_centers, qv.masses, eB0, eB1)
    Qn_A = _window_qn(qv, jac_A, idx, cf, lo, hi)
    Qn_B = _window_qn(qv, jac_B, idx, cf, lo, hi)

    dQ0_A = _compute_dq0_species(qv, jac_A, idx, cf, lo, hi)
    if np.allclose(jac_A, jac_B):
        dQ_cross = dQ0_A.copy()
    else:
        dQ_cross = _compute_dq0_cross_species(
            qv, jac_A, jac_B, idx, cf, lo, hi)

    return {'Qn_A': Qn_A, 'Qn_B': Qn_B, 'dQ_cross': dQ_cross}


def _poi_and_reference(params):
    """(POI particle_id, POI pT, {label: (reference particle_id, eta, pT)}).

    The POI is the record's particle_id in its top-level pT range; each
    subevent's reference is its own particle_id (default: charged hadrons)
    in its own eta and pT ranges."""
    sr = params.get('subevent_ranges') or {}
    labels = sorted(sr)
    if len(labels) != 2:
        raise ValueError("vn2_gap_poi needs exactly two subevents")
    poi_pt = (params.get('poi_range') or {}).get('pT') or params['single_range']['pT']
    ref = {}
    for lab in labels:
        pid = sr[lab].get('particle_id') or {'species': 'charged'}
        pt = sr[lab]['pT'] if sr[lab]['pT'][0] is not None else poi_pt
        ref[lab] = (pid, sr[lab]['eta'], pt)
    return params.get('particle_id'), poi_pt, labels, ref


def _poi_pt_bins(params, poi_pt):
    """POI pT windows: the differential bins of a pT-differential record,
    else the record's pT range."""
    if params.get('differential_var') == 'pT' and params.get('differential_bins'):
        return [tuple(b) for b in params['differential_bins']], True
    return [tuple(poi_pt)], False


def prepare_vn2_gap_poi_2d(qv, params):
    """Identified particle of interest with a separate reference, two subevents (2D).

    POI Q-vectors (record species, top-level pT) and reference Q-vectors
    (subevent species, default charged; subevent pT) in each subevent's
    eta window.  On the boost-invariant container every particle is in both
    windows, so the POI-reference and reference-reference self-pair terms
    (Sum w_A w_B over the particles common to both samples, with the samples'
    charge factors) are kept for the core to subtract.
    """
    poi_pid, poi_pt, labels, ref = _poi_and_reference(params)
    poi_idx, poi_cf, found = _get_species_selection(poi_pid, qv)
    if not found:
        raise ValueError(f"species {poi_pid!r} not in the container")
    pdg_ids = getattr(qv, 'pdg_ids', None)
    if poi_idx is None:
        poi_idx = list(range(qv.Qn.shape[1]))
    pt_bins, diff = _poi_pt_bins(params, poi_pt)
    centers = qv.pt_centers

    def poi_slice(lo, hi):
        if diff:            # differential bins: the sim cells whose centres fall in the bin
            return int(np.searchsorted(centers, lo)), int(np.searchsorted(centers, hi, side='right'))
        return _find_pt_slice_edges(qv.pt_bin_edges, lo, hi)

    out, jacs, ref_sel = {}, {}, {}
    for X, lab in zip('AB', labels):
        rpid, eta, rpt = ref[lab]
        if is_charged(rpid.get('species')):
            ridx, rcf = charged_species_indices(pdg_ids)
        else:
            ridx, rcf, ok = _get_species_selection(rpid, qv)
            if not ok:
                raise ValueError(f"reference species {rpid!r} not in the container")
        jacs[X] = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])
        rlo, rhi = _find_pt_slice_edges(qv.pt_bin_edges, rpt[0], rpt[1])
        out[f'Q_{X}'] = _window_qn(qv, jacs[X], ridx, rcf, rlo, rhi)
        ref_sel[X] = (list(ridx), rcf, rlo, rhi)

    def cross(idx, factor, lo, hi):
        if not idx or hi <= lo:
            return np.zeros(qv.n_events)
        return _compute_dq0_cross_species(qv, jacs['A'], jacs['B'], idx,
                                          np.sqrt(factor), lo, hi)

    p = {'A': [], 'B': []}
    d_pQ = []
    for blo, bhi in pt_bins:
        plo, phi_ = poi_slice(blo, bhi)
        for X in 'AB':
            p[X].append(_window_qn(qv, jacs[X], poi_idx, poi_cf, plo, phi_))
        # POI in A with the reference in B (and B with A): common particles
        # are the POI species that are also reference species, in the common
        # pT range.  Symmetric in A <-> B.
        terms = []
        for Y in ('B', 'A'):
            ridx, rcf, rlo, rhi = ref_sel[Y]
            common = [i for i in poi_idx if i in ridx]
            terms.append(cross(common, poi_cf * rcf, max(plo, rlo), min(phi_, rhi)))
        d_pQ.append(0.5 * (terms[0] + terms[1]))
    out['p_A'] = np.stack(p['A'], axis=-1)        # (n_events, n_harm, n_bins)
    out['p_B'] = np.stack(p['B'], axis=-1)
    out['d_pQ'] = np.stack(d_pQ, axis=-1)          # (n_events, n_bins)
    ia, cfa, la, ha = ref_sel['A']
    ib, cfb, lb, hb = ref_sel['B']
    common_ref = [i for i in ia if i in ib]
    out['d_QQ'] = cross(common_ref, cfa * cfb, max(la, lb), min(ha, hb))
    return out


def prepare_vn2_gap_poi_3d(container, params):
    """Identified particle of interest with a separate reference, two subevents (3D).

    Receives the unselected container (selects_species): the POI and the
    reference are selected from it separately, on unit weights.  Disjoint
    subevents share no particles, so the self-pair terms vanish; overlapping
    windows are refused.
    """
    poi_pid, poi_pt, labels, ref = _poi_and_reference(params)
    (ea0, ea1), (eb0, eb1) = ref[labels[0]][1], ref[labels[1]][1]
    if min(ea1, eb1) > max(ea0, eb0) + 1e-9:
        raise ValueError("vn2_gap_poi on a 3D grid needs disjoint subevents")
    poi = _unit_weights(container.select(poi_pid))
    pt_bins, _ = _poi_pt_bins(params, poi_pt)
    out = {}
    for X, lab in zip('AB', labels):
        rpid, eta, rpt = ref[lab]
        rgrid = _unit_weights(container.select(rpid))
        out[f'p_{X}'] = np.stack([poi.poi_acceptance(eta[0], eta[1], lo, hi) for lo, hi in pt_bins], axis=-1)
        out[f'Q_{X}'] = rgrid.acceptance(eta[0], eta[1], rpt[0], rpt[1])
    n_ev = out['Q_A'].shape[0]
    out['d_pQ'] = np.zeros((n_ev, len(pt_bins)))
    if getattr(poi, 'rapidity_binned', False) and _poi_within_charged(container, poi_pid):
        # a y cell can straddle both eta windows: the expected POI(X) x
        # reference(other) self-pairs, averaged over the two orderings
        (pa, ea, rpa), (pb, eb, rpb) = ref[labels[0]], ref[labels[1]]
        for b, (lo, hi) in enumerate(pt_bins):
            out['d_pQ'][:, b] = 0.5 * (poi.shared((ea[0], ea[1], lo, hi), (eb[0], eb[1], rpb[0], rpb[1]))[:, 0].real
                                       + poi.shared((eb[0], eb[1], lo, hi), (ea[0], ea[1], rpa[0], rpa[1]))[:, 0].real)
    out['d_QQ'] = np.zeros(n_ev)
    return out


def _wrap_vn2_gap_poi(data, w):
    """(n_harm-1) values for one POI window, or harmonic-major
    (h-1)*n_bins + b for pT bins."""
    n_bins = data['p_A'].shape[-1]
    cols = [compute_vn2_gap_poi(data['p_A'][..., b], data['p_B'][..., b], data['Q_A'], data['Q_B'],
                                data['d_pQ'][:, b], data['d_QQ'], w) for b in range(n_bins)]
    return np.stack(cols, axis=1).ravel()


# ── v_n{2}, v_n{4} of a particle of interest (analysis.correlators) ─────────
#
# The particle of interest (POI) is the record's species in the record's
# acceptance (each differential bin narrows it); the reference is charged
# hadrons in the whole acceptance (pT: flow_reference.pT when given).  For
# a charged record POI and reference coincide and the results are the
# integrated v_n{2}, v_n{4}; identified records get differential flow with
# a charged reference (they used to get the charged-hadron value in 2D, and
# an identified-only reference in 3D).  A flow_reference eta window (one)
# sets the reference's eta (CMS: reference |eta| < 2.4, POI |eta| < 1).

def _cumulant_windows(params):
    """(reference (eta, pT), [POI (eta, pT) per bin], differential?)."""
    sk = params.get('single_range', {})
    eta = tuple(sk.get('eta', (-1, 1)))
    pt = tuple(sk.get('pT', (0.1, 10)))
    ref_pt = tuple(params['flow_reference_pT']) if params.get('flow_reference_pT') else pt
    ref_eta = tuple(params['flow_reference_eta']) if params.get('flow_reference_eta') else eta
    var, bins = params.get('differential_var'), params.get('differential_bins') or []
    if var == 'pT' and bins:
        return (ref_eta, ref_pt), [(eta, (lo, hi)) for lo, hi in bins], True
    if var == 'eta' and bins:
        return (ref_eta, ref_pt), [((lo, hi), pt) for lo, hi in bins], True
    return (ref_eta, ref_pt), [(eta, pt)], False


def _poi_species(params):
    pid = params.get('particle_id') or {}
    return pid if pid.get('species') is not None else {'species': 'charged'}


def _stack_bins(per_bin):
    """List of per-bin POI dicts -> arrays with a trailing bin axis."""
    return {k: np.stack([b[k] for b in per_bin], axis=-1) for k in per_bin[0]}


def prepare_cumulant_poi_2d(qv, params, order):
    from analysis.correlators import Container2D, correlator_arrays
    pdg_ids = getattr(qv, 'pdg_ids', None)
    pid = _poi_species(params)
    if is_charged(pid.get('species')):
        poi_idx, _ = charged_species_indices(pdg_ids)
    else:
        poi_idx, _, found = _get_species_selection(pid, qv)
        if not found:
            raise ValueError(f"species {pid.get('species')!r} not in the container")
        if poi_idx is None:
            poi_idx = list(range(qv.Qn.shape[1]))
    ref_idx, _ = charged_species_indices(pdg_ids)
    (r_eta, r_pt), bins, diff = _cumulant_windows(params)
    centers = qv.pt_centers

    def sample(idx, eta, pt, by_centers):
        if by_centers:      # differential bins: the sim cells whose centres fall in the bin
            lo, hi = int(np.searchsorted(centers, pt[0])), int(np.searchsorted(centers, pt[1], side='right'))
        else:
            lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, pt[0], pt[1])
        return {'idx': list(idx), 'pt': (lo, hi),
                'jac': _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])}

    ref = sample(ref_idx, r_eta, r_pt, False)
    n_harm = qv.Qn.shape[2]
    if order >= 6:
        _note_missing_multi(Container2D(qv, ref, ref), order, n_harm, int(params.get('harmonic', 2)))
    cache = {}                  # the sums over the reference alone, the same in every bin
    out = correlator_arrays(Container2D(qv, ref, ref, cache), n_harm, order, which=('ref',))
    by_centers = diff and params.get('differential_var') == 'pT'
    per_bin = [correlator_arrays(Container2D(qv, sample(poi_idx, eta, pt, by_centers), ref, cache),
                                 n_harm, order, which=('poi',)) for eta, pt in bins]
    out.update(_stack_bins(per_bin))
    return out


def _poi_within_charged(container, pid):
    """Are the POI particles reference (charged) particles?"""
    from analysis.qvector import MultiSpeciesGrid
    sp = pid.get('species')
    if is_charged(sp) or not isinstance(container, MultiSpeciesGrid):
        return True          # a grid without species returns the combined charged grid
    pdgs = resolve_species(sp)[1]
    if pdgs is None:
        from analysis.species import _ISOSPIN, _PDG_SETS
        key = str(sp).strip().lower()
        pdgs = _PDG_SETS.get(key) or (_ISOSPIN[key][1] if key in _ISOSPIN else [])
    return bool(pdgs) and all(abs(int(p)) in (211, 321, 2212) for p in pdgs)


def _row_sums(grid, W):
    """Per eta cell, sum over pT of Qn weighted by W (n_eta, n_pt):
    (n_events, n_eta, n_harm) complex128.  Whole-cell windows are 0/1
    rectangles: only their cells are summed (an einsum over the full grid
    per bin made a 40k-event O+O run 2.8x slower); other weights by einsum
    on their bounding box."""
    Q = grid.Qn
    out = np.zeros((Q.shape[0], Q.shape[1], Q.shape[3]), dtype=np.complex128)
    rows, cols = np.nonzero(W.any(axis=1))[0], np.nonzero(W.any(axis=0))[0]
    if not len(rows):
        return out
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    box = W[r0:r1, c0:c1]
    if np.all(box == 1.0):
        out[:, r0:r1] = Q[:, r0:r1, c0:c1, :].sum(axis=2, dtype=np.complex128)
    else:
        out[:, r0:r1] = np.einsum('eiph,ip->eih', Q[:, r0:r1, c0:c1, :], box, dtype=np.complex128)
    return out


def _pair_gap_arrays_3d(poi, ref, overlap, rw, bins, gap):
    """v_n{2} sums over pairs |Delta eta| > gap (eta_gap of a record without
    subevents: the two-particle correlation functions of ATLAS and CMS,
    2 < |Delta eta| < 5; STAR's Delta eta > 0.05 and > 1).  Per eta cell, the
    POI (per bin) and reference Q-vectors; pairs of cells i, j weighted by
    the fraction of their particle pairs beyond the gap
    (QGridData.pair_gap_fractions), self-pairs removed from the diagonal.
    Unit weights.  Same layout as correlator_arrays (N2p, D2p per bin; N2,
    D2), so the v_n{2} cores serve it unchanged.  F applied to the
    reference once (FQ = F Q_ref*), each POI bin summed over its own cells."""
    if poi.rapidity_binned:
        raise ValueError('a pseudorapidity pair gap needs an eta-binned POI grid')
    F = ref.pair_gap_fractions(gap)
    fd = np.diag(F)
    Wr = ref.window_weights(*rw)
    R = _row_sums(ref, Wr)
    Mr, Qr = R[..., 0].real, R[..., 1:]
    FQ = np.matmul(F, np.conj(Qr))                          # (e, i, h): sum_j F_ij Q*_jh
    FM = Mr @ F.T                                           # (e, i): sum_j F_ij M_j
    out = {'N2': np.real(np.einsum('eih,eih->eh', Qr, FQ)) - (Mr @ fd)[:, None],
           'D2': np.einsum('ei,ei->e', Mr, FM) - Mr @ fd}
    n2p, d2p = [], []
    for eta, pt in bins:
        Wp = poi.window_weights(eta[0], eta[1], pt[0], pt[1])
        rows = np.nonzero(Wp.any(axis=1))[0]
        if not len(rows):
            n2p.append(np.zeros_like(out['N2']))
            d2p.append(np.zeros_like(out['D2']))
            continue
        r0, r1 = rows[0], rows[-1] + 1
        P = _row_sums(poi, Wp)[:, r0:r1]
        m, P = P[..., 0].real, P[..., 1:]
        if overlap:                                         # POI particles that are reference particles
            shared = _row_sums(poi, Wp * Wr)[:, r0:r1, 0].real
            sfd = shared @ fd[r0:r1]
        else:
            sfd = np.zeros(m.shape[0])
        n2p.append(np.real(np.einsum('eih,eih->eh', P, FQ[:, r0:r1])) - sfd[:, None])
        d2p.append(np.einsum('ei,ei->e', m, FM[:, r0:r1]) - sfd)
    out['N2p'] = np.stack(n2p, axis=-1)
    out['D2p'] = np.stack(d2p, axis=-1)
    return out


def prepare_cumulant_poi_3d(container, params, order):
    """3D: receives the unselected container (selects_species).  A record
    with eta_gap and no subevents (order 2) correlates only pairs beyond the
    gap (_pair_gap_arrays_3d; until November 2026 the gap was not applied
    on 3D containers).  On 2D containers the gap removes only the pairs of
    a particle with itself (the correlation is flat in rapidity), which the
    distinct-particle sums do already."""
    from analysis.correlators import Container3D, correlator_arrays
    pid = _poi_species(params)
    (r_eta, r_pt), bins, _ = _cumulant_windows(params)
    rw = (r_eta[0], r_eta[1], r_pt[0], r_pt[1])
    gap = float(params.get('eta_gap') or 0.0)
    if order == 2 and gap > 0 and not params.get('subevent_ranges'):
        # The per-event sums do not depend on the class (weights come later):
        # records sharing windows, bins and gap (ATLAS 2967110: 8 classes x
        # 2PC/sub x v2, v3, v4) reuse them, cached on the container.
        import json
        key = (json.dumps(pid, sort_keys=True, default=str), tuple(map(float, rw)),
               tuple((tuple(map(float, e)), tuple(map(float, p))) for e, p in bins), gap)
        cache = container.__dict__.setdefault('_pair_gap_cache', {})
        if key not in cache:
            if len(cache) >= 32:
                cache.clear()
            poi = _unit_weights(container.select(pid))
            ref = _unit_weights(container.select({'species': 'charged'}))
            cache[key] = _pair_gap_arrays_3d(poi, ref, _poi_within_charged(container, pid), rw, bins, gap)
        return dict(cache[key])
    poi = _unit_weights(container.select(pid))
    ref = _unit_weights(container.select({'species': 'charged'}))
    overlap = _poi_within_charged(container, pid)
    n_harm = ref.Qn.shape[-1]
    if order >= 6:
        _note_missing_multi(Container3D(ref, rw, ref, rw, True), order, n_harm, int(params.get('harmonic', 2)))
    out = correlator_arrays(Container3D(ref, rw, ref, rw, True), n_harm, order, which=('ref',))
    per_bin = [correlator_arrays(Container3D(poi, (eta[0], eta[1], pt[0], pt[1]), ref, rw, overlap),
                                 n_harm, order, which=('poi',)) for eta, pt in bins]
    out.update(_stack_bins(per_bin))
    return out


def _poi_core(order, layout):
    """Core for one centrality class.  layout: 'integrated' -> (n_harm-1,);
    'h_major' -> (h-1)*n_bins + b, the layout run_pipeline reads."""
    from analysis.correlators import vn_poi

    def core(data, w):
        v = vn_poi(data, w, order)                     # (n_harm-1, n_bins)
        if layout == 'integrated':
            return v[:, 0]
        return v.ravel()
    return core


def _poi_prepares(order):
    def p2(qv, params):
        return prepare_cumulant_poi_2d(qv, params, order)

    def p3(container, params):
        return prepare_cumulant_poi_3d(container, params, order)
    p2.__name__, p3.__name__ = f'prepare_vn{order}_poi_2d', f'prepare_vn{order}_poi_3d'
    return p2, p3


def prepare_vn4_gap_2d(qv, params):
    """Returns {Q1_A..Q4_A, Q1_B..Q4_B, dQ_cross} for v_n{4}AABB."""
    eA0, eA1, eB0, eB1 = _extract_subevent_eta(params)
    jac_A = _make_jacobian_list(qv.pt_centers, qv.masses, eA0, eA1)
    jac_B = _make_jacobian_list(qv.pt_centers, qv.masses, eB0, eB1)
    return {
        'Q1_A': _compute_weighted_qvectors(qv, jac_A, 1),
        'Q2_A': _compute_weighted_qvectors(qv, jac_A, 2),
        'Q3_A': _compute_weighted_qvectors(qv, jac_A, 3),
        'Q4_A': _compute_weighted_qvectors(qv, jac_A, 4),
        'Q1_B': _compute_weighted_qvectors(qv, jac_B, 1),
        'Q2_B': _compute_weighted_qvectors(qv, jac_B, 2),
        'Q3_B': _compute_weighted_qvectors(qv, jac_B, 3),
        'Q4_B': _compute_weighted_qvectors(qv, jac_B, 4),
        'dQ_cross': _compute_dq0_cross(qv, jac_A, jac_B),
    }


def _extract_2d_pT_bins(params):
    """Return list of (pt_lo, pt_hi) from differential_bins in params."""
    bins = params.get('differential_bins', [])
    if bins:
        return bins
    pT = params.get('single_range', {}).get('pT', {})
    if isinstance(pT, dict):
        edges = pT.get('bins', [])
        if len(edges) > 1:
            return [(edges[i], edges[i+1]) for i in range(len(edges)-1)]
        pT_min = pT.get('min')
        pT_max = pT.get('max')
        if pT_min is not None and pT_max is not None:
            return [(pT_min, pT_max)]
    elif isinstance(pT, (list, tuple)) and len(pT) == 2:
        return [(pT[0], pT[1])]
    return []


def prepare_vn2_gap_diff_pT_2d(qv, params):
    """Data prep for v_n{2}ab pT-differential.

    Pre-computes Qn_A_int, Qn_B_int, and dQ_cross per pT bin so the core
    function only needs weighted averages (no per-bin cuts or jacobians).
    """
    eA0, eA1, eB0, eB1 = _extract_subevent_eta(params)
    Qn_A_full, jac_A = cut_qvectors(qv, eA0, eA1)
    Qn_B_full, jac_B = cut_qvectors(qv, eB0, eB1)
    pt_bins = _extract_2d_pT_bins(params)
    n_pT = len(pt_bins)
    if n_pT == 0:
        return {'Qn_A_int_per_bin': None, 'Qn_B_int_per_bin': None,
                'dQ_cross_per_bin': None, 'params': params}

    n_events = qv.n_events
    n_harm = Qn_A_full.shape[2]
    Qn_A_int_per_bin = np.zeros((n_events, n_harm, n_pT), dtype=np.complex128)
    Qn_B_int_per_bin = np.zeros((n_events, n_harm, n_pT), dtype=np.complex128)
    dQ_cross_per_bin = np.zeros((n_events, n_pT))
    for b, (lo, hi) in enumerate(pt_bins):
        lo_b = int(np.searchsorted(qv.pt_centers, lo))
        hi_b = int(np.searchsorted(qv.pt_centers, hi, side='right'))
        Qn_A_int_per_bin[:, :, b] = sum_over_species_pt(Qn_A_full[:, :, :, lo_b:hi_b])
        Qn_B_int_per_bin[:, :, b] = sum_over_species_pt(Qn_B_full[:, :, :, lo_b:hi_b])
        dQ_cross_per_bin[:, b] = _compute_dq0_cross(qv, jac_A, jac_B, lo_b, min(hi_b, jac_A.shape[1]))
    return {
        'Qn_A_int_per_bin': Qn_A_int_per_bin,
        'Qn_B_int_per_bin': Qn_B_int_per_bin,
        'dQ_cross_per_bin': dQ_cross_per_bin,
    }


def prepare_vn2_gap_diff_eta_2d(qv, params):
    """Data prep for v_n{2}ab η-differential.

    Pre-computes Qn_B_int and dQ_cross per η bin so the core function
    only needs weighted averages (no per-bin cuts or jacobians).
    """
    eA0, eA1, eB0, eB1 = _extract_subevent_eta(params)
    Qn_A_full, jac_A = cut_qvectors(qv, eA0, eA1)
    Qn_A_int = sum_over_species_pt(Qn_A_full)
    pT_range = params.get('single_range', {}).get('pT', (0.1, 10.0))
    pt_lo = int(np.searchsorted(qv.pt_centers, pT_range[0], side='left'))
    pt_hi = int(np.searchsorted(qv.pt_centers, min(pT_range[1], PTCUTS[-1]), side='right'))

    eta_edges = params.get('differential_bins', [])
    eta_bins = [(lo, hi) for lo, hi in eta_edges]
    n_eta = len(eta_bins)
    if n_eta == 0:
        return {'Qn_A_int': Qn_A_int, 'Qn_B_int_per_bin': None,
                'dQ_cross_per_bin': None, 'params': params}

    n_harm = Qn_A_int.shape[1]
    n_events = qv.n_events
    Qn_B_int_per_bin = np.zeros((n_events, n_harm, n_eta), dtype=np.complex128)
    dQ_cross_per_bin = np.zeros((n_events, n_eta))
    for b, (lo, hi) in enumerate(eta_bins):
        Qn_B_cut = cut_qvectors(qv, lo, hi)[0]
        Qn_B_int_per_bin[:, :, b] = sum_over_species_pt(Qn_B_cut)
        jac_B_sub = _make_jacobian_list(qv.pt_centers, qv.masses, lo, hi)
        dQ_cross_per_bin[:, b] = _compute_dq0_cross(qv, jac_A, jac_B_sub,
                                                     pt_lo, min(pt_hi, jac_A.shape[1]))
    return {
        'Qn_A_int': Qn_A_int,
        'Qn_B_int_per_bin': Qn_B_int_per_bin,
        'dQ_cross_per_bin': dQ_cross_per_bin,
        'params': params,
    }


# ── prepare_data_3d functions (grid-based) ───────────────────────────

def prepare_vn2_single_3d(grid, params):
    """Returns {Qn, dQ0} from a QGridData for v_n{2} single-acceptance.

    For unit-weighted particles dQ0 = Q0 (Σ 1² = Σ 1 = N).  Charge-symmetry
    scaling (grid.charge_factor, applied by MultiSpeciesGrid.select) must be
    squared on the self-correlation term, so dQ0 = Q0 * charge_factor — this
    mirrors the 2D prepares' inline CF**2 on dQ0 and keeps v_n{2} invariant.
    """
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    pt = sk.get('pT', (0.1, 10))
    Qn = grid.acceptance(eta[0], eta[1], pt[0], pt[1])
    cf = getattr(grid, 'charge_factor', 1.0)
    dQ0 = Qn[:, 0].real.copy() * cf  # Σ 1² = Q0; CF**2 via Qn (×CF) × dQ0 (×CF)
    return {'Qn': Qn, 'dQ0': dQ0}


def prepare_vn2_gap_3d(grid, params):
    """Returns {Qn_A, Qn_B, dQ_cross} from a QGridData for v_n{2}ab.

    Each subevent sum enters the correlation linearly, so a window that
    cuts a cell takes the cell with its overlap fraction (uniform in eta):
    ALICE's |Delta eta| > 1.4 subevents, -0.8 < eta < -0.7 and 0.7 < eta <
    0.8, are half a cell of a 0.2-wide grid (until November 2026 whole cells
    by edge snapping: the first window took the cell [-0.8, -0.6], the
    second none, and v2 was 0).  The particles of a cell inside both
    windows are expected self-pairs, sum f_A f_B Q0 (dQ_cross; zero for
    disjoint windows).  Windows on cell edges are unchanged.
    """
    sr = params.get('subevent_ranges', {})
    if len(sr) < 2:
        eA = params.get('single_range', {}).get('eta', (-1, 1))
        eB = eA
    else:
        labels = sorted(sr.keys())
        eA = sr[labels[0]]['eta']
        eB = sr[labels[1]]['eta']
    pt = params.get('single_range', {}).get('pT', (0.1, 10))
    pt0, pt1 = pt[0], pt[1]
    Qn_A = grid.acceptance_fractional(eA[0], eA[1], pt0, pt1)
    Qn_B = grid.acceptance_fractional(eB[0], eB[1], pt0, pt1)
    WA = grid.window_weights(eA[0], eA[1], pt0, pt1, fractional=True)
    WB = grid.window_weights(eB[0], eB[1], pt0, pt1, fractional=True)
    shared = WA * WB
    if shared.any():
        dQ_cross = np.einsum('ijk,jk->i', grid.Qn[..., 0].real, shared)
    else:
        dQ_cross = np.zeros(grid.n_events, dtype=np.float64)
    return {'Qn_A': Qn_A, 'Qn_B': Qn_B, 'dQ_cross': dQ_cross}


def prepare_vn4_gap_3d(grid, params):
    """Returns {Q1_A..Q4_A, Q1_B..Q4_B, dQ_cross} for v_n{4}AABB.

    Unit-weighted 3D particles → Q1 = Q2 = Q3 = Q4 per subevent.
    Disjoint η ranges → dQ_cross = 0.
    """
    sr = params.get('subevent_ranges', {})
    labels = sorted(sr.keys())
    eA = sr[labels[0]]['eta']
    eB = sr[labels[1]]['eta']
    pt = params.get('single_range', {}).get('pT', (0.1, 10))
    pt0, pt1 = pt[0], pt[1]
    Qn_A = grid.acceptance(eA[0], eA[1], pt0, pt1)
    Qn_B = grid.acceptance(eB[0], eB[1], pt0, pt1)
    dQ_cross = np.zeros(grid.n_events, dtype=np.float64)
    return {
        'Q1_A': Qn_A, 'Q2_A': Qn_A.copy(), 'Q3_A': Qn_A.copy(), 'Q4_A': Qn_A.copy(),
        'Q1_B': Qn_B, 'Q2_B': Qn_B.copy(), 'Q3_B': Qn_B.copy(), 'Q4_B': Qn_B.copy(),
        'dQ_cross': dQ_cross,
    }


# ── 3D differential aliases (per-bin params → delegate to integrated 3D) ──

def _prepare_vn2_gap_diff_3d(grid, params):
    """For vn2_gap_diff_pT/eta: per-bin params narrow subevent's range."""
    return prepare_vn2_gap_3d(grid, params)

# ── core_fn wrappers (uniform interface: data_dict, w) ────────────────

def _wrap_vn2_single_mor(data, w):
    return compute_vn2_single_mor(data['Qn'], data['dQ0'], w)


def _wrap_vn2_gap(data, w):
    return compute_vn2_subevent_per_cent(data['Qn_A'], data['Qn_B'], data['dQ_cross'], w)


def _wrap_vn4_gap(data, w):
    if 'Qn_A' in data and 'Qn' not in data:
        raise ValueError("vn4 gap requires higher-power Q-vectors (Q1_A..Q4_B); "
                         "not available from 3D data")
    return _core_vn4_gap(
        data['Q1_A'], data['Q2_A'], data['Q3_A'], data['Q4_A'],
        data['Q1_B'], data['Q2_B'], data['Q3_B'], data['Q4_B'],
        data['dQ_cross'], w,
    )


def _wrap_vn2_gap_diff_pT(data, w):
    if data.get('Qn_A_int_per_bin') is None:
        return np.array([])
    return _core_vn2_gap_diff_pT_all_bins(
        data['Qn_A_int_per_bin'], data['Qn_B_int_per_bin'],
        data['dQ_cross_per_bin'], w)


def _wrap_vn2_gap_diff_eta(data, w):
    return _core_vn2_gap_diff_eta_all_bins(
        data['Qn_A_int'], data['Qn_B_int_per_bin'],
        data['dQ_cross_per_bin'], w)


# ── Yield / multiplicity prepare + wrappers ─────────────────────────────────

# ── Windows and per-bin sums for yields and <pT> (eta, or y with one mass) ──

def _yield_windows(params):
    """(var, [(lo, hi)], mass): the record's eta or y bins (differential_eta,
    differential_y, or per-eta/y yields), else its one window; mass the
    assumed mass of a y window (kinematic_range.y.mass), else None."""
    sk = params.get('single_range') or {}
    mass = sk.get('y_mass')
    var, bins = params.get('differential_var'), params.get('differential_bins') or []
    if bins and var is None and not mass:
        var = 'eta'                      # bins without a named variable: eta bins (as before)
    if var in ('eta', 'y') and bins:
        return var, [(float(a), float(b)) for a, b in bins], mass
    eta = sk.get('eta') or (None, None)
    if eta[0] is not None and eta[1] is not None:
        return 'eta', [(float(eta[0]), float(eta[1]))], None
    y = sk.get('y') or (None, None)
    return 'y', ([(float(y[0]), float(y[1]))] if y[0] is not None and y[1] is not None else []), mass


# ── linear window sums (yields, <pT>): cut pT cells ─────────────────────────
#
# A record's pT window need not follow the container's cells (ATLAS O+O
# pT > 0.27 GeV on 0.2 GeV cells).  The prepares sum every window with the
# cut cell at its flat share (uniform in pT^2) and attach a 'pt_subcell'
# block; the core replaces the flat share by the share of the local model of
# the class-averaged spectrum (analysis.spectra_shape, as for spectra; the
# pT-weighted share for sums of pT), per class and jackknife replicate
# (_pt_subcell_corrected).  Until November 2026 an integrated 3D <pT> and
# every 2D yield or <pT> snapped the window to whole cells (pT > 0.27 on
# 0.2 GeV cells: <pT> from 0.4, +16%; 2D yields -24%), and 3D yields and
# per-bin <pT> kept the flat share (+-3% on a thermal toy).

def _pt_cut(edges, pt):
    """((lo, hi), fp, parts) of a pT window on the container's cells: the
    window (a bound within 1e-9 of an edge on it, clipped to the cells), the
    flat share of every cell (overlap uniform in pT^2, as
    QGridData.window_weights) and the cells it covers only in part,
    ((cell, lo, hi), ...)."""
    e = np.asarray(edges, dtype=float)
    lo = e[0] if pt[0] is None else max(float(pt[0]), e[0])
    hi = e[-1] if pt[1] is None else min(float(pt[1]), e[-1])
    lo, hi = (float(e[np.argmin(np.abs(e - x))]) if np.min(np.abs(e - x)) <= 1e-9 else float(x)
              for x in (lo, hi))
    fp = _overlap_fractions(e, lo, hi, _pt_squared)
    return (lo, hi), fp, tuple((int(c), lo, hi) for c in np.nonzero((fp > 0.0) & (fp < 1.0))[0])


def _subcell_block(edges, parts, cell_counts, terms, mass, var, windows, count_term, flat_share):
    """The 'pt_subcell' block of a prepare (see _pt_subcell_corrected).

    cell_counts: (cells, (n_events, n_windows, len(cells))), the counts of the
    neighbours of the cut cells (a cut cell's own count is the count term's
    'part'); flat_share: the flat share of every part when each term's flat
    sum is that share times its 'part' (eta windows on eta grids, 2D), else
    None and the terms carry their 'flat' sums (mapped windows)."""
    return {'edges': tuple(float(x) for x in edges), 'parts': parts,
            'cells': cell_counts[0], 'cell_counts': cell_counts[1], 'terms': terms, 'mass': float(mass),
            'eta_windows': tuple((float(a), float(b)) for a, b in windows) if var == 'eta' else None,
            'count_term': count_term, 'flat_share': flat_share}


def _needed_cells(parts, n_pt):
    """The cells whose class-averaged counts fix the shape of the cut cells."""
    return sorted({k for c, _, _ in parts for k in (c - 1, c, c + 1) if 0 <= k < n_pt})


def _cell_window_sums(cols, Wc):
    """cols (n_events, n_axis, k) per-cell sums, Wc (n_windows, n_axis, k) window
    weights -> (n_events, n_windows, k): one matrix product per cell."""
    if not cols.shape[2]:
        return np.zeros((cols.shape[0], Wc.shape[0], 0))
    return np.stack([np.asarray(cols[:, :, j], dtype=float) @ Wc[:, :, j].T for j in range(cols.shape[2])], axis=2)


def _linear_sums_3d(grid, arrays, var, windows, pt, mass, shape_mass):
    """Window sums of per-cell arrays on a 3D grid, per event and window.

    arrays: ((name, source, weight), ...), source 'count' (the grid's
    counts) or an (n_events, n_axis, n_pt) array, weight the share of a cut
    cell it takes ('count', or 'pT' for sums of pT).  Cells count by overlap
    (QGridData.window_weights: eta by overlap, y windows mapped per pT
    cell); a pT cell the window cuts enters at its flat share.  Returns
    ({name: (n_events, n_windows)}, 'pt_subcell' block or None), divided by
    nsamples.  One eta window on an eta grid: separable sums (the counts
    from the summed-area tables)."""
    n_ev, n_win = grid.n_events, len(windows)
    ns = np.asarray(grid.nsamples, dtype=float)[:, None]
    pt_int = getattr(grid, 'pt_integrated', False)
    n_pt = grid.Qn.shape[2]
    if pt_int:
        fp, parts = np.ones(n_pt), ()
    else:
        pt, fp, parts = _pt_cut(grid.pt_edges, pt)
    if not windows:
        return {name: np.zeros((n_ev, 0)) for name, _, _ in arrays}, None

    def src(a, cells=None):
        if isinstance(a, str):
            return grid.Qn[:, :, :, 0].real if cells is None else grid.Qn[:, :, cells, 0].real
        return a if cells is None else a[:, :, cells]

    sums = {}
    if n_win == 1 and var == 'eta' and not grid.rapidity_binned:
        fe = _overlap_fractions(grid.eta_edges, windows[0][0], windows[0][1])
        ie, ip = np.nonzero(fe)[0], np.nonzero(fp)[0]
        for name, a, _ in arrays:
            if not len(ie) or not len(ip):
                sums[name] = np.zeros((n_ev, 1))
            elif isinstance(a, str):
                sums[name] = grid._separable_sum(fe, fp)[:, :1].real / ns
            else:
                e0, e1, p0, p1 = ie[0], ie[-1] + 1, ip[0], ip[-1] + 1
                sums[name] = np.einsum('ijk,j,k->i', a[:, e0:e1, p0:p1], fe[e0:e1], fp[p0:p1],
                                       dtype=np.float64)[:, None] / ns
        if parts:
            W = np.outer(fe, fp)[None]
            Wfull = np.broadcast_to(fe[None, :, None], (1, len(fe), n_pt))
    else:
        W = np.stack([grid.window_weights(lo, hi, pt[0], pt[1], var=var, mass=mass, fractional=True)
                      for lo, hi in windows])
        Wf = W.reshape(n_win, -1).T
        for name, a, _ in arrays:
            sums[name] = np.asarray(src(a), dtype=float).reshape(n_ev, -1) @ Wf / ns
        if parts:   # whole cells in the window (y windows mapped at the cell centre)
            Wfull = np.stack([grid.window_weights(lo, hi, grid.pt_edges[0], grid.pt_edges[-1], var=var,
                                                  mass=mass, fractional=True) for lo, hi in windows])
    if not parts:
        return sums, None
    pc = [c for c, _, _ in parts]
    count_term = next((name for name, a, _ in arrays if isinstance(a, str)), None)
    cells = [c for c in _needed_cells(parts, n_pt) if count_term is None or c not in pc]
    cc = _cell_window_sums(src('count', cells), Wfull[:, :, cells]) / ns[:, :, None]
    # eta windows on an eta grid are separable: each term's flat part is the
    # flat share times its whole-cell 'part' (not stored)
    direct = var == 'eta' and not grid.rapidity_binned
    terms = {}
    for name, a, wt in arrays:
        cols = src(a, pc)
        terms[name] = {'weight': wt, 'part': _cell_window_sums(cols, Wfull[:, :, pc]) / ns[:, :, None]}
        if not direct:      # mapped windows: the flat part is not proportional to the whole cell's
            terms[name]['flat'] = _cell_window_sums(cols, W[:, :, pc]).sum(axis=2) / ns
    return sums, _subcell_block(grid.pt_edges, parts, (tuple(cells), cc), terms, shape_mass, var, windows,
                                count_term, tuple(float(fp[c]) for c in pc) if direct else None)


def _linear_sums_2d(qv, arrays, species_idx, var, windows, mass, pt, shape_mass, scale=1.0):
    """As _linear_sums_3d on the boost-invariant container: sources 'count'
    or (n_events, n_species, n_pt) arrays, the per-particle weights of every
    window (_bin_weights_2d), the selected species; sums times scale (the
    charge factor)."""
    n_ev, n_win = qv.n_events, len(windows)
    ns = np.asarray(qv.nsamples, dtype=float)[:, None]
    pt, fp, parts = _pt_cut(qv.pt_bin_edges, pt)
    if not windows:
        return {name: np.zeros((n_ev, 0)) for name, _, _ in arrays}, None
    Wb = _bin_weights_2d(qv, var, windows, mass)

    def src(a):
        a = qv.Qn[:, :, 0, :].real if isinstance(a, str) else a
        return a[:, species_idx, :] if species_idx is not None else a
    if species_idx is not None:
        Wb = Wb[:, species_idx, :]
    W = (Wb * fp[None, None, :]).reshape(n_win, -1).T
    sums = {name: np.asarray(src(a), dtype=float).reshape(n_ev, -1) @ W / ns * scale for name, a, _ in arrays}
    if not parts:
        return sums, None
    pc = [c for c, _, _ in parts]
    count_term = next((name for name, a, _ in arrays if isinstance(a, str)), None)
    cells = [c for c in _needed_cells(parts, len(fp)) if count_term is None or c not in pc]
    cc = _cell_window_sums(src('count')[:, :, cells], Wb[:, :, cells]) / ns[:, :, None] * scale
    terms = {name: {'weight': wt, 'part': _cell_window_sums(src(a)[:, :, pc], Wb[:, :, pc]) / ns[:, :, None] * scale}
             for name, a, wt in arrays}
    return sums, _subcell_block(qv.pt_bin_edges, parts, (tuple(cells), cc), terms, shape_mass, var, windows,
                                count_term, tuple(float(fp[c]) for c in pc))


def _pt_subcell_corrected(data, w):
    """data with the flat share of every cut pT cell replaced by the share of
    the class's spectrum (analysis.spectra_shape.window_shares: the local
    model of the class-averaged spectrum in each window, fitted to the
    neighbouring cells; the pT-weighted share for sums of pT).  Each term
    gains sum_parts f x (the cut cell's sum in the window, whole cell) minus
    the flat part the prepare included; data without a block, or a class
    without weight, is returned as it is.  (The share of a rapidity
    density applies to the whole cell's count in a mapped window, not to
    the count in the window mapped at the part's pT: that carried a factor
    <dy/deta>_cell / <dy/deta>_part, -0.6% at y_pi pT > 0.27 on 0.2 GeV
    cells.)"""
    sub = data.get('pt_subcell') if isinstance(data, dict) else None
    w = np.asarray(w, dtype=float)
    if not sub or not w.sum() > 0:
        return data
    from analysis.spectra_shape import window_shares
    # class-averaged counts per window and cell (einsum, not BLAS: a small
    # product per class and replicate, where threaded BLAS spent more in
    # system time than in work); the cut cells' own counts from the count term
    sw = w.sum()
    terms = sub['terms']
    n_win = next(iter(terms.values()))['part'].shape[1]
    mean = np.full((n_win, len(sub['edges']) - 1), np.nan)
    mean[:, list(sub['cells'])] = np.einsum('i,iwk->wk', w, sub['cell_counts']) / sw
    if sub.get('count_term') is not None:
        mean[:, [c for c, _, _ in sub['parts']]] = np.einsum('i,iwp->wp', w, terms[sub['count_term']]['part']) / sw
    weights = tuple(sorted({t['weight'] for t in terms.values()}))
    f = window_shares(sub['edges'], mean, sub['parts'], sub['mass'], sub['eta_windows'], weights)
    f0 = None if sub.get('flat_share') is None else np.asarray(sub['flat_share'], dtype=float)[None, :]
    out = dict(data)
    for name, t in terms.items():
        if f0 is not None:
            corr = np.einsum('iwp,wp->iw', t['part'], f[t['weight']] - f0)
        else:
            corr = np.einsum('iwp,wp->iw', t['part'], f[t['weight']]) - t['flat']
        x = np.asarray(data[name], dtype=float)
        out[name] = x + (corr if x.ndim == 2 else corr[:, 0])
    return out


def _bin_weights_2d(qv, var, windows, mass):
    """(n_bins, n_species, n_pt) per-particle weights of each window on the
    boost-invariant container: the dy/deta Jacobian of an eta window, the
    true-rapidity extent of a y window of one assumed mass, or the window
    width of a true-rapidity window; per unit of the container's rapidity."""
    from analysis.observables_2d import _make_jacobian_list, rapidity_window_extent
    out = []
    for lo, hi in windows:
        if var == 'eta':
            j = _make_jacobian_list(qv.pt_centers, qv.masses, lo, hi)
        elif mass is not None:
            j = np.array([rapidity_window_extent(qv.pt_centers, m, lo, hi, float(mass)) for m in qv.masses])
        else:
            j = np.full((len(qv.masses), len(qv.pt_centers)), hi - lo)
        out.append(j / (2.0 * qv.rap_max))
    return np.stack(out)


def _with_subcell(d, sub):
    """d with its 'pt_subcell' block, if any."""
    if sub is not None:
        d['pt_subcell'] = sub
    return d


def prepare_yield_2d(qv, params):
    """Extract Q0 in the eta/pT acceptance for dNch/deta.

    dy-mode: when the record specifies kinematic_range.y and no eta, return
    raw (un-Jacobian-weighted) counts normalized by the rapidity width —
    the natural dN/dy of a flat-y container.  A pT cell the window cuts:
    _linear_sums_2d.
    """
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    species_idx, charge_factor, species_found = _get_species_selection(
        params.get('particle_id'), qv)
    if not species_found:
        z = np.zeros(qv.n_events)
        return {'Q0': z, 'delta_eta': 1.0}
    y = sk.get('y') or (None, None)
    if (eta[0] is None or eta[1] is None) and sk.get('y_mass') is not None and y[0] is not None:
        # a rapidity window computed with one assumed mass (ATLAS y_pi): per
        # species and pT, its true-rapidity extent
        var, win, mass, delta = 'y', (y[0], y[1]), sk['y_mass'], y[1] - y[0]
    elif eta[0] is None or eta[1] is None:
        # dy mode: no Jacobian; the whole flat container over its rapidity width
        var, win, mass, delta = 'y', (-qv.rap_max, qv.rap_max), None, 2.0 * qv.rap_max
    else:
        var, win, mass, delta = 'eta', (eta[0], eta[1]), None, abs(eta[1] - eta[0])
    sums, sub = _linear_sums_2d(qv, (('Q0', 'count', 'count'),), species_idx, var, [win], mass,
                                sk.get('pT', (0.1, 10)), _shape_mass(params), scale=charge_factor)
    return _with_subcell({'Q0': sums['Q0'][:, 0], 'delta_eta': delta}, sub)


def prepare_yield_3d(grid, params):
    """Extract Q0 from grid for dNch/dη, normalized by nsamples.

    The charge-symmetry factor is already baked into ``grid`` by
    ``MultiSpeciesGrid.select`` (grid.charge_factor), so no extra factor is
    applied here.  A raw combined grid carries charge_factor=1.  Cells cut
    by the window count by overlap (a window off the grid -- e.g. a
    lab-frame window shifted into the container frame -- would otherwise
    snap to whole cells while dividing by its own width); a cut pT cell:
    _linear_sums_3d.
    """
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    pt = sk.get('pT', (0.1, 10))
    if eta[0] is None or eta[1] is None:
        # A rapidity window (dN/dy of an identified species): per pT cell,
        # the eta window of the species' mass (grid.mass, set by the species
        # selection).  A mixture (charged hadrons) has no single mass: NaN.
        # (Until November 2026 every rapidity-window yield was 0 on 3D.)
        y = sk.get('y') or (None, None)
        mass = sk.get('y_mass') if sk.get('y_mass') is not None else getattr(grid, 'mass', None)
        if y[0] is None or y[1] is None or mass is None:
            return {'Q0': np.full(grid.n_events, np.nan), 'delta_eta': 1.0}
        var, win, mass, delta = 'y', (y[0], y[1]), float(mass), y[1] - y[0]
    else:
        var, win, mass, delta = 'eta', (eta[0], eta[1]), None, abs(eta[1] - eta[0])
    sums, sub = _linear_sums_3d(grid, (('Q0', 'count', 'count'),), var, [win], pt, mass, _shape_mass(params))
    return _with_subcell({'Q0': sums['Q0'][:, 0], 'delta_eta': delta}, sub)


def prepare_yield_3d_per_eta(grid, params):
    """Per-eta-bin Q0 from a 3D grid for dNch/deta(eta).

    Reads ``params['differential_bins']`` (the eta bin edges from the
    curated record's ``kinematic_range.eta.bins``).  For each eta bin
    [lo, hi], extracts Q0 from the grid (integrated over the record's
    pT range).  Returns a per-event per-eta-bin Q0 array plus the bin
    widths so the wrapper can divide by delta_eta per bin.

    The charge-symmetry factor is already baked into ``grid`` by
    ``MultiSpeciesGrid.select`` (grid.charge_factor), so no extra
    factor is applied here.
    """
    n_events = grid.n_events
    z = np.zeros(n_events)
    sk = params.get('single_range', {})
    bins = params.get('differential_bins') or []
    n_eta_bins = max(len(bins), 1)
    if not bins:
        return {'Q0_per_eta': np.zeros((n_events, n_eta_bins)),
                'delta_eta_per_bin': np.zeros(n_eta_bins)}
    pt = sk.get('pT', (0.1, 10))
    pt = (pt[0], min(pt[1], 1e9) if pt[1] else 1e9)
    var, windows, mass = _yield_windows(params)
    if var == 'y' and mass is None:
        mass = getattr(grid, 'y_mass', None) if getattr(grid, 'rapidity_binned', False) else getattr(grid, 'mass', None)
        if mass is None:           # true rapidity of a mixture: no single mass
            return {'Q0_per_eta': np.full((n_events, len(windows)), np.nan),
                    'delta_eta_per_bin': np.array([hi - lo for lo, hi in windows])}
    # all bins in one pass (fractional cells: eta by overlap, y mapped per pT
    # cell; a cut pT cell shared by the class's spectrum in the core)
    sums, sub = _linear_sums_3d(grid, (('Q0_per_eta', 'count', 'count'),), var, windows, pt, mass,
                                _shape_mass(params))
    return _with_subcell({'Q0_per_eta': sums['Q0_per_eta'],
                          'delta_eta_per_bin': np.array([abs(hi - lo) for lo, hi in windows])}, sub)


def prepare_yield_2d_per_eta(qv, params):
    """Per-bin dN/deta(eta) or dN/dy(y) on the boost-invariant container:
    the Jacobian (eta bins) or true-rapidity extent (y bins of one assumed
    mass) of every bin, one pass."""
    var, windows, mass = _yield_windows(params)
    species_idx, charge_factor, found = _get_species_selection(params.get('particle_id'), qv)
    widths = np.array([abs(hi - lo) for lo, hi in windows])
    if not found or not windows:
        return {'Q0_per_eta': np.zeros((qv.n_events, max(len(windows), 1))), 'delta_eta_per_bin': widths}
    sk = params.get('single_range') or {}
    sums, sub = _linear_sums_2d(qv, (('Q0_per_eta', 'count', 'count'),), species_idx, var, windows, mass,
                                sk.get('pT', (0.1, 10)), _shape_mass(params), scale=charge_factor)
    return _with_subcell({'Q0_per_eta': sums['Q0_per_eta'], 'delta_eta_per_bin': widths}, sub)


def _wrap_yield_per_eta(data, w):
    """Per-bin dNch/deta(eta_i) = <Q0_per_eta[e, i]> / delta_eta[i].

    Returns a length-n_eta_bins array (the per-bin value, cent-averaged
    over the events in the cent bin); a cut pT cell shared by the class's
    spectrum (_pt_subcell_corrected).
    """
    data = _pt_subcell_corrected(data, w)
    return compute_yield_dNch_deta_per_eta(
        data['Q0_per_eta'], data['delta_eta_per_bin'], w)


def _wrap_yield(data, w):
    data = _pt_subcell_corrected(data, w)
    return compute_yield_dNch_deta(data['Q0'], data['delta_eta'], w)


# ── Spectra prepare + wrappers ──────────────────────────────────────────────

def prepare_spectra_2d(qv, params):
    """Extract Q0 per measurement pT bin for invariant yield.

    dy-mode: when the record specifies ``kinematic_range.y`` and no eta,
    use the flat-y container directly.  The raw counts are normalised by
    the full plateau width ``2*rap_max`` (matching dN/dy), so the
    invariant yield is obtained with ``delta_eta = 2*rap_max``.
    """
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    species_idx, charge_factor, species_found = _get_species_selection(
        params.get('particle_id'), qv)
    if not species_found:
        n_meas = len(_extract_2d_pT_bins(params))
        return {'Q0_pt': np.zeros((qv.n_events, n_meas)) if n_meas else None,
                'pt_centers': np.zeros(n_meas) if n_meas else None,
                'pt_widths': np.zeros(n_meas) if n_meas else None,
                'delta_eta': 1.0}
    meas_bins = _extract_2d_pT_bins(params)
    n_meas = len(meas_bins)
    if n_meas == 0:
        return {'Q0_pt': None, 'pt_centers': None, 'pt_widths': None,
                'delta_eta': 1.0}

    pt_edges = qv.pt_bin_edges
    Q0_pt = np.zeros((qv.n_events, n_meas))
    pt_centers = np.zeros(n_meas)
    pt_widths = np.zeros(n_meas)

    y = sk.get('y') or (None, None)
    if sk.get('y_mass') is not None and y[0] is not None and y[1] is not None:
        # Rapidity computed with one assumed mass (e.g. y_pi): per species
        # and pT, the window's true-rapidity extent; yield per unit of it.
        Qn, _ = cut_qvectors_rapidity(qv, y[0], y[1], float(sk['y_mass']))
        if species_idx is not None:
            Qn = Qn[:, species_idx, :, :]
        counts = Qn[:, :, 0, :].real.sum(axis=1) * charge_factor
        for b, (lo, hi) in enumerate(meas_bins):
            Q0_pt[:, b] = _partial_counts(counts, pt_edges, lo, hi)
            pt_centers[b] = (lo + hi) / 2
            pt_widths[b] = hi - lo
        return {'Q0_pt': Q0_pt, 'subcell': _subcell_2d(counts, pt_edges, meas_bins), 'pt_centers': pt_centers,
                'pt_widths': pt_widths, 'delta_eta': y[1] - y[0]}

    if eta[0] is None or eta[1] is None:
        # dy mode: no Jacobian; counts are per unit rapidity over the
        # full plateau.  Divide by nsamples, then let the wrapper divide
        # by the plateau width.
        counts_raw = qv.Qn[:, :, 0, :].real
        if species_idx is not None:
            counts_raw = counts_raw[:, species_idx, :]
        counts = (counts_raw.sum(axis=1) / qv.nsamples[:, None]
                  * charge_factor)
        for b, (lo, hi) in enumerate(meas_bins):
            Q0_pt[:, b] = _partial_counts(counts, pt_edges, lo, hi)
            pt_centers[b] = (lo + hi) / 2
            pt_widths[b] = hi - lo
        return {'Q0_pt': Q0_pt, 'subcell': _subcell_2d(counts, pt_edges, meas_bins), 'pt_centers': pt_centers,
                'pt_widths': pt_widths, 'delta_eta': 2.0 * qv.rap_max}

    Qn, _ = cut_qvectors(qv, eta[0], eta[1])
    if species_idx is not None:
        Qn = Qn[:, species_idx, :, :]
    counts = Qn[:, :, 0, :].real.sum(axis=1) * charge_factor
    for b, (lo, hi) in enumerate(meas_bins):
        Q0_pt[:, b] = _partial_counts(counts, pt_edges, lo, hi)
        pt_centers[b] = (lo + hi) / 2
        pt_widths[b] = hi - lo

    delta_eta = abs(eta[1] - eta[0])
    return {'Q0_pt': Q0_pt, 'subcell': _subcell_2d(counts, pt_edges, meas_bins), 'pt_centers': pt_centers,
            'pt_widths': pt_widths, 'delta_eta': delta_eta}


def prepare_spectra_3d(grid, params):
    """Extract Q0 per pT bin from grid for invariant yield, normalized by nsamples."""
    if getattr(grid, 'pt_integrated', False):
        n_meas = max(len(params.get('differential_bins') or []), 1)
        return {'Q0_pt': None, 'pt_centers': None, 'pt_widths': None,
                'delta_eta': 1.0}
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    y = sk.get('y') or (None, None)
    ymass = sk.get('y_mass')
    if ymass is None and (eta[0] is None or eta[1] is None):
        # A true-rapidity window of an identified species: its own mass
        # (set by the species selection); unknown for mixtures.
        ymass = getattr(grid, 'mass', None)
    if ymass is not None and y[0] is not None and y[1] is not None:
        meas_bins = _extract_2d_pT_bins(params)
        Q0_pt, sub = grid.spectrum_counts(y[0], y[1], meas_bins, var='y', mass=float(ymass), parts=True)
        return {'Q0_pt': Q0_pt / grid.nsamples[:, None], 'subcell': _per_sample(sub, grid.nsamples),
                'pt_centers': np.array([(lo + hi) / 2 for lo, hi in meas_bins]),
                'pt_widths': np.array([hi - lo for lo, hi in meas_bins]), 'delta_eta': y[1] - y[0]}
    if eta[0] is None or eta[1] is None:
        return {'Q0_pt': None, 'pt_centers': None, 'pt_widths': None, 'delta_eta': 1.0}
    meas_bins = _extract_2d_pT_bins(params)
    # partial cells by overlap fraction: measurement bins need not follow the
    # grid (a 0.2-0.3 bin on 0.15/0.25/0.35 cells); one pass for all bins
    Q0_pt, sub = grid.spectrum_counts(eta[0], eta[1], meas_bins, parts=True)
    pt_centers = np.array([(lo + hi) / 2 for lo, hi in meas_bins])
    pt_widths = np.array([hi - lo for lo, hi in meas_bins])

    delta_eta = abs(eta[1] - eta[0])
    return {'Q0_pt': Q0_pt / grid.nsamples[:, None], 'subcell': _per_sample(sub, grid.nsamples),
            'pt_centers': pt_centers, 'pt_widths': pt_widths, 'delta_eta': delta_eta}


def _per_sample(sub, nsamples):
    """The per-event arrays of a spectrum_counts subcell block divided by nsamples."""
    if sub is None:
        return None
    ns = np.asarray(nsamples, float)[:, None]
    return dict(sub, cell_counts=sub['cell_counts'] / ns, part_counts=sub['part_counts'] / ns)


def _subcell_2d(counts, edges, bins):
    """The subcell block (analysis.spectra_shape) of _partial_counts: its
    shares are uniform in pT (overlap / width)."""
    from analysis.spectra_shape import partial_cells
    e = np.asarray(edges, float)
    pc = partial_cells(e, bins)
    return {'cell_edges': tuple(float(x) for x in e), 'parts': tuple((c, lo, hi) for _, c, lo, hi in pc),
            'part_bins': tuple(b for b, *_ in pc),
            'f0': tuple((min(hi, e[c + 1]) - max(lo, e[c])) / (e[c + 1] - e[c]) for _, c, lo, hi in pc),
            'cell_counts': counts,
            'part_counts': (np.stack([counts[:, c] for _, c, _, _ in pc], axis=1) if pc
                            else np.zeros((counts.shape[0], 0)))}


def _partial_counts(counts, edges, lo, hi):
    """Integrate per-bin counts over ``[lo, hi]`` assuming uniform density.

    ``counts`` has shape (n_events, n_bins); ``edges`` has n_bins+1 entries.
    This correctly handles measurement bins narrower or wider than the
    simulation bins (the isobar campaign's uniform 41-bin grid is coarser
    than the 0.05-wide experimental bins at low pT).
    """
    out = np.zeros(counts.shape[0])
    for b in range(counts.shape[1]):
        e0 = edges[b]
        e1 = edges[b + 1]
        overlap = min(hi, e1) - max(lo, e0)
        if overlap > 0:
            out += counts[:, b] * (overlap / (e1 - e0))
    return out


# Spectrum forms (particle_spectra value_type): the invariant yield
# 1/(2 pi pT) d2N/(dpT dy), or d2N/(dpT dy) itself.
SPECTRUM_FORMS = {'invariant_yield': 'invariant', 'dN_dpT_dy': 'dN_dpT', 'd2N_dpT_dy': 'dN_dpT'}


def _shape_mass(params):
    """The m_T mass of the sub-cell shape (analysis.spectra_shape): an assumed
    rapidity mass (y_pi), else the species' mass; the pion's for charged
    hadrons and for species without one."""
    sk = params.get('single_range') or {}
    if sk.get('y_mass') is not None:
        return float(sk['y_mass'])
    from analysis.qvector import SPECIES_MASS
    from analysis.species import resolve_species
    pid = params.get('particle_id') or {}
    try:
        pdgs = resolve_species(pid.get('species'))[1] or []
    except Exception:          # noqa: BLE001 -- unknown species: the pion
        pdgs = []
    masses = [SPECIES_MASS[abs(int(p))] for p in pdgs if abs(int(p)) in SPECIES_MASS]
    return float(masses[0]) if len(set(masses)) == 1 else 0.13957


def _outside_pt_range(container, bins):
    """Per bin, whether it lies wholly outside the container's pT range: the
    container holds no particles there whatever the model does (a tuple: not
    per event).  A bin inside the range without particles is not outside."""
    edges = getattr(container, 'pt_bin_edges', None)
    if edges is None:
        edges = getattr(container, 'pt_edges', None)
    if edges is None or len(edges) < 2:
        return (False,) * len(bins)
    lo_c, hi_c = float(edges[0]), float(edges[-1])
    return tuple(bool(lo >= hi_c - 1e-9 or hi <= lo_c + 1e-9) for lo, hi in bins)


def _one_particle_counts(container, params, bins):
    """(one, share) per pT bin, tuples.  one: what a single stored particle in
    the bin adds to Q0_pt x nsamples (the charge factor; on 2D also the
    window's share of the rapidity plateau, averaged over the species and the
    bin's cells); share: the largest flat share of a cell in the bin, so
    that Q0_pt / share is the count of a cell that the bin cuts."""
    from analysis.observables_2d import rapidity_window_extent
    from analysis.qvector import _overlap_fractions, _pt_squared
    two_d = getattr(container, 'pt_bin_edges', None) is not None
    edges = np.asarray(container.pt_bin_edges if two_d else container.pt_edges, dtype=float)
    fp = [_overlap_fractions(edges, float(lo), float(hi), None if two_d else _pt_squared) for lo, hi in bins]
    share = tuple(float(f.max()) for f in fp)
    if not two_d:
        return (float(getattr(container, 'charge_factor', 1.0)),) * len(bins), share
    idx, cf, found = _get_species_selection(params.get('particle_id'), container)
    if not found:
        return (0.0,) * len(bins), share
    masses = np.asarray(container.masses, dtype=float)
    masses = masses if idx is None else masses[list(idx)]
    sk = params.get('single_range') or {}
    eta, y = sk.get('eta', (-1, 1)), sk.get('y') or (None, None)
    pt = np.asarray(container.pt_centers, dtype=float)
    if sk.get('y_mass') is not None and y[0] is not None and y[1] is not None:
        window, assumed = y, float(sk['y_mass'])
    elif eta[0] is not None and eta[1] is not None:
        window, assumed = eta, 0.0
    else:                       # dN/dy: the whole plateau
        return (float(cf),) * len(bins), share
    a = np.mean([rapidity_window_extent(pt, m, window[0], window[1], assumed) for m in masses],
                axis=0) / (2.0 * container.rap_max)
    return tuple(float(cf * (f @ a) / f.sum()) if f.any() else 0.0 for f in fp), share


def spectra_empty_error(data, w):
    """The error of a spectrum's empty bins in one class, 0 for the others.

    A bin in which the class holds no particle has the value 0, a result,
    but the jackknife, which sees only the events' spread, gives it zero
    error.  Its error here is the yield of one particle.  An event of weight
    w and nsamples n measures a yield y per event by a Poisson count n y,
    so the class value has the variance y sum(w^2 / n) / (sum w)^2 and the
    effective count (value^2 / variance) is one at

        y1 = sum(w^2 / n) / (sum w)^2                (1 / (N n) for equal events),

    times what one particle counts (charge factor, window).  A bin is empty
    when its cells hold less than that: no particle, or only particles of
    events that hardly belong to the class (a weight of 1e-50 in the tail of
    its Poisson edge).  Bins that cut a cell with particles are not empty,
    however small the share (analysis.spectra_shape) they get."""
    if data.get('Q0_pt') is None:
        return np.array([])
    w = np.asarray(w, dtype=float)
    sw = w.sum()
    one, share = np.asarray(data['one_particle'], dtype=float), np.asarray(data['cell_share'], dtype=float)
    if not sw > 0:
        return np.zeros(len(one))
    y1 = one * (w ** 2 @ data['inv_nsamples']) / sw ** 2
    empty = (w @ data['Q0_pt']) / sw < y1 * share * (1 - 1e-9)
    norm = 1.0 / (data['pt_widths'] * data['delta_eta'])
    if data.get('_spectrum_form') != 'dN_dpT':
        norm = norm / (2.0 * np.pi * data['pt_centers'])
    return np.where(empty & ~np.asarray(data['outside'], dtype=bool), y1 * norm, 0.0)


def _spectrum_form(prepare):
    """Tag the prepared data with the record's spectrum form."""
    def wrapped(container, params):
        d = prepare(container, params)
        if isinstance(d, dict):
            bins = _extract_2d_pT_bins(params)
            d['outside'] = _outside_pt_range(container, bins)
            if d.get('Q0_pt') is not None:
                d['one_particle'], d['cell_share'] = _one_particle_counts(container, params, bins)
                d['inv_nsamples'] = 1.0 / np.asarray(container.nsamples, dtype=float)
            d['_spectrum_form'] = SPECTRUM_FORMS.get(params.get('value_type') or 'invariant_yield', 'invariant')
            d['shape_mass'] = _shape_mass(params)
            # the Jacobian of a spectrum per unit eta (none for a rapidity window)
            sk = params.get('single_range') or {}
            eta = sk.get('eta') or (None, None)
            d['shape_eta'] = (tuple(float(x) for x in eta)
                              if eta[0] is not None and eta[1] is not None and sk.get('y_mass') is None else None)
        return d
    wrapped.__name__, wrapped.__doc__ = prepare.__name__, prepare.__doc__
    return wrapped


def _wrap_spectra(data, w):
    """The invariant yield per bin; the cells a bin covers in part are shared
    by the class-averaged log-linear shape of the invariant yield
    (analysis.spectra_shape), not uniformly: every cell keeps its count,
    bins of whole cells are unchanged (until November 2026 a bin inside a
    cell repeated the cell average).  A bin outside the container's pT range
    is NaN, not computed (until December 2026: 0 with zero error); a bin
    inside it without particles stays 0."""
    if data.get('Q0_pt') is None:
        return np.array([])
    sub = data.get('subcell')
    w = np.asarray(w, dtype=float)
    if sub and sub['parts'] and w.sum() >= 2:
        from analysis.spectra_shape import shares
        mean = w @ data['Q0_pt'] / w.sum()
        f = shares(sub['cell_edges'], w @ sub['cell_counts'] / w.sum(), sub['parts'],
                   mass=data.get('shape_mass', 0.0), eta_window=data.get('shape_eta'))
        np.add.at(mean, list(sub['part_bins']), (f - np.asarray(sub['f0'])) * (w @ sub['part_counts'] / w.sum()))
        out = mean / (2 * np.pi * data['pt_centers'] * data['pt_widths'] * data['delta_eta'])
    else:
        out = compute_spectra_invariant_yield(
            data['Q0_pt'], data['pt_centers'], data['pt_widths'],
            data['delta_eta'], w)
    if data.get('_spectrum_form') == 'dN_dpT':
        # d2N/(dpT dy) = 2 pi pT_c x the invariant yield of the bin
        # (exactly: the counts over the bin width and the window).
        out = out * 2.0 * np.pi * data['pt_centers']
    outside = data.get('outside') or ()
    return np.where(outside, np.nan, out) if any(outside) else out


# ── Mean-pT prepare + wrapper ───────────────────────────────────────────────

def _mean_pt_moments(qv, counts_raw):
    """Numerator source for mean-pT: exact Sum pT when stored, else the
    bin-midpoint estimate  Sum_b N_b * pT_mid(b)  (error O(width^2 x spectral
    curvature), negligible on fine pT grids)."""
    if getattr(qv, 'sum_pt', None) is not None:
        return qv.sum_pt
    mids = 0.5 * (qv.pt_bin_edges[:-1] + qv.pt_bin_edges[1:])
    return counts_raw * mids[np.newaxis, np.newaxis, :]


def prepare_mean_pt_2d(qv, params):
    """Weighted Sum w*pT and Sum w in the eta/pT acceptance.

    dy-mode: record specifies y (no eta); flat-y selection => uniform
    per-particle weights over the raw container.
    """
    z = np.zeros(qv.n_events)
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    species_idx, _, found = _get_species_selection(params.get('particle_id'), qv)
    if not found:
        return {'num': z, 'den': z}
    num_src_full = _mean_pt_moments(qv, qv.Qn[:, :, 0, :].real)
    var, windows, mass = _yield_windows(params)
    per_bin = (params.get('differential_var') in ('eta', 'y') and params.get('differential_bins')) \
        or (var == 'y' and mass is not None)
    if not per_bin:
        # one eta window (Jacobian weights), or dy mode: the whole flat
        # container, uniform weights
        var, windows, mass = (('eta', [(eta[0], eta[1])], None) if eta[0] is not None and eta[1] is not None
                              else ('y', [(-qv.rap_max, qv.rap_max)], None))
    # per eta or y bin, or one window: the same per-particle weights in
    # numerator and denominator; a cut pT cell shared in the core
    sums, sub = _linear_sums_2d(qv, (('den', 'count', 'count'), ('num', num_src_full, 'pT')), species_idx,
                                var, windows, mass, sk.get('pT', (0.1, 10)), _shape_mass(params))
    if per_bin:
        _mean_pt_pooled_only(params)
        return _with_subcell({'num': sums['num'], 'den': sums['den']}, sub)
    return _with_subcell({'num': sums['num'][:, 0], 'den': sums['den'][:, 0],
                          'events': params.get('averaging') == 'events'}, sub)


def prepare_mean_pt_3d(grid, params):
    """Sum w*pT and Sum w from a 3D grid (sum_pt slot or bin midpoints)."""
    if getattr(grid, 'pt_integrated', False):
        return {'num': np.full(grid.n_events, np.nan),
                'den': np.full(grid.n_events, np.nan)}
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    pt = sk.get('pT', (0.1, 10))
    if getattr(grid, 'sum_pt', None) is not None:
        num_src = grid.sum_pt
    else:
        mids = 0.5 * (grid.pt_edges[:-1] + grid.pt_edges[1:])
        num_src = grid.Qn[:, :, :, 0].real * mids[np.newaxis, np.newaxis, :]
    var, windows, mass = _yield_windows(params)
    per_bin = (params.get('differential_var') in ('eta', 'y') and params.get('differential_bins')) \
        or (var == 'y' and mass is not None)
    if not per_bin:
        # one eta window, or a rapidity window (<pT> of an identified
        # species) with the species' mass per pT cell (until November 2026
        # every rapidity window gave 0/0)
        y = sk.get('y') or (None, None)
        var, windows, mass = (('eta', [(eta[0], eta[1])], None) if eta[0] is not None and eta[1] is not None
                              else ('y', [(y[0], y[1])] if y[0] is not None and y[1] is not None else [], None))
    if var == 'y' and mass is None:
        mass = getattr(grid, 'y_mass', None) if getattr(grid, 'rapidity_binned', False) else getattr(grid, 'mass', None)
    if (var == 'y' and mass is None) or not windows:
        # a mixture has no mass: NaN
        nan = np.full((grid.n_events, len(windows)) if per_bin else grid.n_events, np.nan)
        return {'num': nan, 'den': nan}
    # all windows in one pass: cells by overlap (eta), or y windows mapped per
    # pT cell; a cut pT cell shared by the class's spectrum in the core
    # (until November 2026 an integrated eta window snapped pT to whole
    # cells: pT > 0.27 GeV on 0.2 GeV cells started at 0.4)
    sums, sub = _linear_sums_3d(grid, (('den', 'count', 'count'), ('num', num_src, 'pT')), var, windows, pt,
                                None if mass is None else float(mass), _shape_mass(params))
    if per_bin:
        _mean_pt_pooled_only(params)
        return _with_subcell({'num': sums['num'], 'den': sums['den']}, sub)
    return _with_subcell({'num': sums['num'][:, 0], 'den': sums['den'][:, 0],
                          'events': params.get('averaging') == 'events'}, sub)


def _mean_pt_pooled_only(params):
    if params.get('averaging') == 'events':
        raise ValueError('mean_pT averaging events is implemented for one window (integrated)')


def _wrap_mean_pt(data, w):
    data = _pt_subcell_corrected(data, w)
    num, den = np.asarray(data['num']), np.asarray(data['den'])
    if num.ndim == 2:              # per eta or y bin; a bin without particles is NaN
        w = np.asarray(w, dtype=float)
        if w.sum() < 2:
            return np.full(num.shape[1], np.nan)
        d, n = w @ den, w @ num
        return np.where(d > 0, n / np.where(d > 0, d, 1.0), np.nan)
    if data.get('events'):
        # <[pT]>: the mean of the events' [pT] with the class weights (an
        # event without particles in the window has none and is left out);
        # the pooled sum pT / sum N is higher by cov(N, [pT]) / <N>
        w = np.asarray(w, dtype=float)
        ok = (den > 0) & (w > 0)
        sw = float(np.sum(w[ok]))
        if not sw > 0:
            return np.array([np.nan])
        return np.array([float(np.sum(w[ok] * num[ok] / den[ok])) / sw])
    return compute_mean_pt(num, den, w)


# ── pT-fluctuation + transverse-energy prepares ─────────────────────────────

def prepare_pT_fluct_2d(qv, params):
    """Per-event sums for the ALICE two-particle pT correlator (compute_pT_fluct).

    Each particle of a species and pT bin carries the acceptance weight a:
    the probability to be in the record's eta window on the flat-y container
    (the Jacobian over the plateau, cut_qvectors; 1 in dy mode) times the
    share of its pT bin inside the record's pT window (uniform in pT^2).  The
    distinct pairs need the second-weight sums Σa², Σa² pT, Σa² pT² (until
    November 2026 an eta window gave NaN and dy mode ignored the pT window).
    """
    from analysis.qvector import _overlap_fractions, _pt_squared
    z = np.full(qv.n_events, np.nan)
    subs = _pT_fluct_subevents(params)
    # with subevents single_range is subevent A's: the full window (the mean
    # pT) is the record's own
    sk = params.get('poi_range', {}) if subs else params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    species_idx, _, found = _get_species_selection(params.get('particle_id'), qv)
    if not found:
        return {'s1': z, 's2': z, 'n': z}
    c_full = qv.Qn[:, :, 0, :].real
    mids = 0.5 * (qv.pt_bin_edges[:-1] + qv.pt_bin_edges[1:])
    if getattr(qv, 'sum_pt', None) is not None:
        s1_src = qv.sum_pt
    else:   # bin-midpoint estimate (validated vs Everett <pT> to <0.5%)
        s1_src = c_full * mids[np.newaxis, np.newaxis, :]
    if getattr(qv, 'sum_pt2', None) is not None:
        s2_src = qv.sum_pt2
    else:
        s2_src = c_full * (mids ** 2)[np.newaxis, np.newaxis, :]
    pt = sk.get('pT') or (None, None)
    lo = 0.0 if pt[0] is None else float(pt[0])
    hi = float(qv.pt_bin_edges[-1]) if pt[1] is None else min(float(pt[1]), float(qv.pt_bin_edges[-1]))
    fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, lo, hi, _pt_squared), dtype=float)
    if eta[0] is None or eta[1] is None:
        a = np.tile(fpt, (len(qv.masses), 1))
    else:
        jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])
        a = jac / (2.0 * qv.rap_max) * fpt[np.newaxis, :]
    if species_idx is not None:
        c, s1_src, s2_src, a = (c_full[:, species_idx, :], s1_src[:, species_idx, :], s2_src[:, species_idx, :],
                                a[species_idx, :])
    else:
        c = c_full
    # each of the event's nsamples particlizations counts 1/nsamples: weight
    # a/ns, so the second-weight sums take 1/ns^2 (until November 2026 1/ns,
    # which subtracted the self-pairs ns times over: negative correlations)
    ns = qv.nsamples
    ns2 = ns * ns
    a2 = a * a
    out = {'n': (c * a).sum(axis=(1, 2)) / ns, 's1': (s1_src * a).sum(axis=(1, 2)) / ns,
           's2': (s2_src * a2).sum(axis=(1, 2)) / ns2, 't0': (c * a2).sum(axis=(1, 2)) / ns2,
           't1': (s1_src * a2).sum(axis=(1, 2)) / ns2}
    out['raw'] = params.get('value_type') == '<dpt1_dpt2>'
    out['squared'] = params.get('value_type') == PT_FLUCT_SQUARED
    out['events'] = _pT_fluct_events(params)
    base = _pT_fluct_baseline(params, (lo, hi))
    if base is not None:   # charged multiplicity in the baseline windows
        out['mult'] = _baseline_mult_2d(qv, base)
    if subs:
        ws = {}
        for lab, (e, p) in subs.items():
            p = (lo if p[0] is None else float(p[0]), hi if p[1] is None else float(p[1]))
            wl = (_make_jacobian_list(qv.pt_centers, qv.masses, e[0], e[1]) / (2.0 * qv.rap_max)
                  * np.asarray(_overlap_fractions(qv.pt_bin_edges, p[0], p[1], _pt_squared), dtype=float)[None, :])
            ws[lab] = wl[species_idx, :] if species_idx is not None else wl
        out['sub'] = _pT_fluct_sub_sums(c, s1_src, s2_src, ws['A'], ws['B'], ns,
                                        lambda arr, wt: (arr * wt).sum(axis=(1, 2)))
    return out


def _pT_fluct_subevents(params):
    """{A: (eta, pT), B: (eta, pT)} of a two-subevent pT-fluctuation record
    (particles AB: STAR 2937844, i in A and j in B), else None."""
    sr = params.get('subevent_ranges') or {}
    if not sr:
        return None
    if sorted(sr) != ['A', 'B']:
        raise ValueError("pT fluctuations: two subevents A and B (particles: AB)")
    out = {}
    for lab, r in sr.items():
        eta = tuple(r.get('eta') or (None, None))
        if None in eta:
            raise ValueError(f"pT fluctuations: subevent {lab} needs an eta window")
        out[lab] = (eta, tuple(r.get('pT') or (None, None)))
    return out


def _pT_fluct_sub_sums(c, s1_src, s2_src, aA, aB, ns, wsum):
    """Per-event sums of the pairs across subevents A and B
    (compute_pT_fluct's `sub`): each subevent's S0, S1 (weight a/ns) and the
    sums over particles in both, Σ a_A a_B pT^k / ns^2."""
    ns2 = ns * ns
    ab = aA * aB
    return {'na': wsum(c, aA) / ns, 's1a': wsum(s1_src, aA) / ns, 'nb': wsum(c, aB) / ns,
            's1b': wsum(s1_src, aB) / ns, 'c0': wsum(c, ab) / ns2, 'c1': wsum(s1_src, ab) / ns2,
            'c2': wsum(s2_src, ab) / ns2}


def prepare_pT_fluct_3d(grid, params):
    """Per-event sums for compute_pT_fluct on a 3D grid.  A particle of a
    cell carries the cell's share of the record's window a (overlap
    fraction, uniform in eta and pT^2; on a rapidity-binned grid the eta
    window mapped per pT cell), as on 2D: the distinct pairs come from the
    second-weight sums (Σa², Σa² pT, Σa² pT²); cells inside the window have
    a = 1, the unit-weight estimator.  Until November 2026 whole cells were
    taken, and an upper limit on a cell edge took the next cell too (pT
    0.15-2.0 on 0.2 GeV cells summed 0.2-2.2)."""
    z = np.full(grid.n_events, np.nan)
    if getattr(grid, 'pt_integrated', False):
        return {'s1': z, 's2': z, 'n': z}
    subs = _pT_fluct_subevents(params)
    sk = params.get('poi_range', {}) if subs else params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    if eta[0] is None or eta[1] is None:
        return {'s1': z, 's2': z, 'n': z}
    pt = sk.get('pT') or (0.1, 10)
    pt = (0.0 if pt[0] is None else float(pt[0]), 1e9 if pt[1] is None else float(pt[1]))
    ns = grid.nsamples
    c = grid.Qn[..., 0].real
    mids = 0.5 * (grid.pt_edges[:-1] + grid.pt_edges[1:])
    s1_src = grid.sum_pt if getattr(grid, 'sum_pt', None) is not None else c * mids[np.newaxis, np.newaxis, :]
    s2_src = (grid.sum_pt2 if getattr(grid, 'sum_pt2', None) is not None
              else c * (mids ** 2)[np.newaxis, np.newaxis, :])
    a = np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
    a2 = a * a

    def wsum(arr, wt, p=1):   # a particle of one of nsamples particlizations: weight a/ns
        return np.einsum('ijk,jk->i', arr, wt) / ns ** p

    out = {'n': wsum(c, a), 's1': wsum(s1_src, a), 's2': wsum(s2_src, a2, 2), 't0': wsum(c, a2, 2),
           't1': wsum(s1_src, a2, 2), 'raw': params.get('value_type') == '<dpt1_dpt2>',
           'squared': params.get('value_type') == PT_FLUCT_SQUARED, 'events': _pT_fluct_events(params)}
    base = _pT_fluct_baseline(params, pt)
    if base is not None:   # multiplicity in the baseline windows (cut cells by overlap)
        out['mult'] = _baseline_mult_3d(grid, base)
    if subs:
        ws = {}
        for lab, (e, p) in subs.items():
            p = (pt[0] if p[0] is None else float(p[0]), pt[1] if p[1] is None else float(p[1]))
            ws[lab] = np.asarray(grid.window_weights(e[0], e[1], p[0], p[1], fractional=True), dtype=float)
        out['sub'] = _pT_fluct_sub_sums(c, s1_src, s2_src, ws['A'], ws['B'], ns,
                                        lambda arr, wt: np.einsum('ijk,jk->i', arr, wt))
    return out


def _pT_fluct_events(params):
    """True for STAR's event average of pair averages (record `averaging:
    events`), False for ALICE's pooled pairs (`pairs`, the default)."""
    av = params.get('averaging') or 'pairs'
    if av not in ('pairs', 'events'):
        raise ValueError(f"pT fluctuations: averaging {av!r} (pairs | events)")
    return av == 'events'


def _pT_fluct_baseline(params, pt):
    """(eta windows, pT range) of a pT-fluctuation record's
    `multiplicity_baseline` (pT default: the record's), or None."""
    mb = params.get('multiplicity_baseline') or None
    if not mb:
        return None
    eta = [(float(e['min']), float(e['max'])) for e in (mb.get('eta') or [])]
    if not eta:
        raise ValueError("multiplicity_baseline needs eta windows")
    mpt = mb.get('pT') or {}
    lo = mpt.get('min', 0.0 if pt[0] is None else pt[0])
    hi = mpt.get('max', 100.0 if pt[1] is None else pt[1])
    return eta, (float(lo), float(hi))


def _baseline_mult_2d(qv, base):
    """Charged multiplicity per event in the baseline windows (2D)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    c_full = qv.Qn[:, :, 0, :].real
    jac = sum(_make_jacobian_list(qv.pt_centers, qv.masses, e0, e1) for e0, e1 in base[0])
    fm = np.asarray(_overlap_fractions(qv.pt_bin_edges, *base[1], _pt_squared), dtype=float)
    return (c_full[:, idx, :] * (jac[idx, :] * fm[np.newaxis, :])[np.newaxis]).sum(axis=(1, 2)) / qv.nsamples


def _baseline_mult_3d(grid, base):
    """Multiplicity per event in the baseline windows (3D, cut cells by overlap)."""
    c = grid.Qn[..., 0].real
    return sum(_window_sum(grid, c, w_eta, base[1], fractional=True) for w_eta in base[0]) / grid.nsamples


# value_type of <Delta pT_i Delta pT_j> / <<pT>>^2 (STAR's preliminary isobar
# <delta pT^2>/<pT>^2): the covariance over the squared mean, no root
PT_FLUCT_SQUARED = '<dpt1_dpt2>/<pT>^2'


def _wrap_pT_fluct(data, w):
    return compute_pT_fluct(data['s1'], data['s2'], data['n'], w, data.get('t0'), data.get('t1'),
                            data.get('mult'), raw=data.get('raw', False), events=data.get('events', False),
                            squared=data.get('squared', False), sub=data.get('sub'))


# ── flow-[pT] correlations rho(v_n^2, [pT]) (analysis.flow_pt) ──

def _rho_settings(params):
    """Harmonic, cov methods, var(v_n^2) terms, c_k window and the windows
    {name: ((eta_lo, eta_hi), (pT_lo, pT_hi))} of a rho_vn2_pT record."""
    from analysis.flow_pt import COV_WINDOWS
    n = int(params.get('harmonic') or 2)
    method = params.get('covariance_method') or 'three_subevent'
    cov_methods = (['two_subevent', 'three_subevent'] if method == 'combined_subevent' else [method])
    for m in cov_methods:
        if m not in COV_WINDOWS:
            raise ValueError(f"rho(v_n^2, [pT]): covariance_method {method!r}")
    var_terms = dict(params.get('variance_terms') or {'c4': 'two_subevent', 'c2': 'two_subevent'})
    ck = params.get('ck_window') or 'B'
    full = params.get('poi_range') or {}
    f_eta, f_pt = tuple(full.get('eta') or (None, None)), tuple(full.get('pT') or (None, None))
    if None in f_eta or None in f_pt:
        raise ValueError("rho(v_n^2, [pT]) needs kinematic_range eta and pT")
    wins = {'full': (f_eta, f_pt)}
    for label, r in (params.get('subevent_ranges') or {}).items():
        pt = r.get('pT') or (None, None)
        wins[label] = (tuple(r['eta']), f_pt if None in pt else tuple(pt))
    if var_terms.get('c2') == 'none' or not set(var_terms.values()) <= {'standard', 'two_subevent', 'none'}:
        raise ValueError(f"rho(v_n^2, [pT]): variance_terms {var_terms} (c4 standard | two_subevent | none: "
                         "<v_n^2>^2 alone, STAR's rho_n; c2 standard | two_subevent)")
    if ck not in ('full', 'A', 'B', 'C', 'two_subevent'):
        raise ValueError(f"rho(v_n^2, [pT]): ck_window {ck!r} (full | A | B | C | two_subevent)")
    used = ({'full', 'A', 'C'} if ck == 'two_subevent' else {ck})
    used |= {w for m in cov_methods for grp in COV_WINDOWS[m] for w in grp}
    used |= {'A', 'C'} if 'two_subevent' in var_terms.values() else set()
    missing = sorted(used - set(wins))
    if missing:
        raise ValueError(f"rho(v_n^2, [pT]) needs subevents {missing}")
    q = params.get('value_type')
    if q not in ('rho_n', 'cov_n', 'cov_n_over_pT'):
        raise ValueError(f"flow_pT_correlations value_type {q!r} (rho_n | cov_n | cov_n_over_pT)")
    return n, cov_methods, var_terms, ck, {k: wins[k] for k in used | {'full'}}, q


def _rho_data(S, params, settings, mult):
    from analysis import flow_pt
    n, cov_methods, var_terms, ck, _wins, q = settings
    out = flow_pt.event_sums(S, n, cov_methods, var_terms, ck)
    if S.missing:
        print(f"  note: harmonics {sorted(S.missing)} not stored; their coincidence terms dropped")
    out.update(quantity=q, cov_methods=list(cov_methods), var_terms=var_terms)
    if mult is not None:
        out['mult'] = mult
    return out


def prepare_rho_vn2_pT_2d(qv, params):
    """Charged species of the boost-invariant container, each window a
    weight per (species, pT bin): the eta-window Jacobian over the plateau
    times the pT share (analysis.flow_pt.CellSums)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis.flow_pt import CellSums
    settings = _rho_settings(params)
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)                  # (ev, species, pT, h)
    c = Qn[..., 0].real
    mids = 0.5 * (qv.pt_bin_edges[:-1] + qv.pt_bin_edges[1:])
    s1 = qv.sum_pt[:, idx] if getattr(qv, 'sum_pt', None) is not None else c * mids
    s2 = qv.sum_pt2[:, idx] if getattr(qv, 'sum_pt2', None) is not None else c * mids ** 2
    windows = {}
    for name, (eta, pt) in settings[4].items():
        jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])[idx, :] / (2.0 * qv.rap_max)
        fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)
        windows[name] = jac * fpt[np.newaxis, :]
    S = CellSums(Qn, c, s1, s2, windows, qv.nsamples)
    base = _pT_fluct_baseline(params, settings[4]['full'][1])
    return _rho_data(S, params, settings, _baseline_mult_2d(qv, base) if base else None)


def prepare_rho_vn2_pT_3d(grid, params):
    """Unit-weight cells of the charged grid, each window the cells' overlap
    shares (QGridData.window_weights)."""
    from analysis.flow_pt import CellSums
    settings = _rho_settings(params)
    if getattr(grid, 'pt_integrated', False):
        raise ValueError("rho(v_n^2, [pT]) needs pT-binned grids")
    c = grid.Qn[..., 0].real
    mids = 0.5 * (grid.pt_edges[:-1] + grid.pt_edges[1:])
    s1 = grid.sum_pt if getattr(grid, 'sum_pt', None) is not None else c * mids
    s2 = grid.sum_pt2 if getattr(grid, 'sum_pt2', None) is not None else c * mids ** 2
    windows = {name: np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
               for name, (eta, pt) in settings[4].items()}
    S = CellSums(grid.Qn, c, s1, s2, windows, grid.nsamples)
    base = _pT_fluct_baseline(params, settings[4]['full'][1])
    return _rho_data(S, params, settings, _baseline_mult_3d(grid, base) if base else None)


def _wrap_rho_vn2_pT(data, w):
    from analysis import flow_pt
    return flow_pt.core(data, w)


# ── multi-particle cumulants, standard and three-subevent (analysis.multi_cumulants) ──

def _multi_cumulant_data(S, st, mult, n_harm):
    from analysis import multi_cumulants
    lead, _coinc = multi_cumulants.needed_harmonics(st)
    if max(lead) >= n_harm:
        raise ValueError(f"multi-particle cumulants need Q_{max(lead)}; the container stores harmonics below "
                         f"{n_harm}")
    out = multi_cumulants.event_sums(S, st)
    if S.missing:
        print(f"  note: harmonics {sorted(S.missing)} not stored; their coincidence terms dropped")
    if mult is not None:
        if not np.any(np.asarray(mult) > 0):
            raise ValueError("multiplicity_baseline: no particles in its windows")
        out['mult'] = mult
    return out


def prepare_multi_cumulant_2d(qv, params):
    """Charged species of the boost-invariant container, each window a weight
    per (species, pT bin): the eta-window Jacobian over the plateau times the
    pT share (analysis.multi_cumulants.SharedSums)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis import multi_cumulants
    st = multi_cumulants.settings(params)
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)                  # (ev, species, pT, h)
    windows = {}
    for name, (eta, pt) in st['windows'].items():
        jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])[idx, :] / (2.0 * qv.rap_max)
        fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)
        windows[name] = jac * fpt[np.newaxis, :]
    tag = ('2d', tuple(idx))
    S = multi_cumulants.SharedSums(Qn, windows, st['windows'], qv.nsamples, owner=qv.Qn, tag=tag)
    base = _pT_fluct_baseline(params, st['windows']['full'][1])
    mult = None
    if base:
        key = ('mult', tuple(base[0]), tuple(base[1]))
        mult = multi_cumulants.cached(qv.Qn, tag, key, lambda: _baseline_mult_2d(qv, base))
    return _multi_cumulant_data(S, st, mult, Qn.shape[-1])


def prepare_multi_cumulant_3d(grid, params):
    """Unit-weight cells of the charged grid, each window the cells' overlap
    shares (QGridData.window_weights)."""
    from analysis import multi_cumulants
    st = multi_cumulants.settings(params)
    windows = {name: np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
               for name, (eta, pt) in st['windows'].items()}
    S = multi_cumulants.SharedSums(grid.Qn, windows, st['windows'], grid.nsamples, tag='3d')
    base = _pT_fluct_baseline(params, st['windows']['full'][1])
    mult = None
    if base:
        key = ('mult', tuple(base[0]), tuple(base[1]))
        mult = multi_cumulants.cached(grid.Qn, '3d', key, lambda: _baseline_mult_3d(grid, base))
    return _multi_cumulant_data(S, st, mult, grid.Qn.shape[-1])


# ── higher moments of the event-by-event mean pT (analysis.pt_moments) ──

def _pt_moments_data(R, q, norm, mult):
    out = {'R': R, 'quantity': q, 'normalization': norm}
    if mult is not None:
        if not np.any(np.asarray(mult) > 0):
            raise ValueError("multiplicity_baseline: no particles in its windows")
        out['mult'] = mult
    return out


def prepare_pt_moments_2d(qv, params):
    """Charged species of the boost-invariant container: per (species, pT)
    cell the count, sum pT and sum pT^2 (bin centres where not stored), the
    window weight the eta-window Jacobian over the plateau times the pT
    share."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis import pt_moments
    q, norm, (eta, pt) = pt_moments.settings(params)
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    c = qv.Qn[:, idx, 0, :].real
    mids = np.asarray(qv.pt_centers, dtype=float)
    s1 = qv.sum_pt[:, idx] if getattr(qv, 'sum_pt', None) is not None else c * mids
    s2 = qv.sum_pt2[:, idx] if getattr(qv, 'sum_pt2', None) is not None else None
    jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])[idx, :] / (2.0 * qv.rap_max)
    a = jac * np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)[None, :]
    n = c.shape[0]
    R = pt_moments.power_sums(c.reshape(n, -1), np.asarray(s1).reshape(n, -1),
                              None if s2 is None else np.asarray(s2).reshape(n, -1), a.reshape(-1), qv.nsamples,
                              pt_moments.ORDER[q])
    base = _pT_fluct_baseline(params, pt)
    return _pt_moments_data(R, q, norm, _baseline_mult_2d(qv, base) if base else None)


def prepare_pt_moments_3d(grid, params):
    """Unit-weight cells of the charged grid: count, sum pT and sum pT^2
    (cell centres where not stored), the window's overlap shares."""
    from analysis import pt_moments
    q, norm, (eta, pt) = pt_moments.settings(params)
    if getattr(grid, 'pt_integrated', False):
        raise ValueError("[pT] moments need pT-binned grids")
    c = grid.Qn[..., 0].real
    mids = 0.5 * (grid.pt_edges[:-1] + grid.pt_edges[1:])
    s1 = grid.sum_pt if getattr(grid, 'sum_pt', None) is not None else c * mids
    s2 = grid.sum_pt2 if getattr(grid, 'sum_pt2', None) is not None else None
    a = np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
    n = c.shape[0]
    R = pt_moments.power_sums(c.reshape(n, -1), np.asarray(s1).reshape(n, -1),
                              None if s2 is None else np.asarray(s2).reshape(n, -1),
                              np.broadcast_to(a, c.shape[1:]).reshape(-1), grid.nsamples, pt_moments.ORDER[q])
    base = _pT_fluct_baseline(params, pt)
    return _pt_moments_data(R, q, norm, _baseline_mult_3d(grid, base) if base else None)


def _wrap_pt_moments(data, w):
    from analysis import pt_moments
    return pt_moments.core(data, w)


# ── Event fractions (multiplicity distributions in classes) ─────────────────

def prepare_event_fraction(container, params):
    """The fraction of the cross section in a class (multiplicity_distribution
    records with value_type event_fraction: ALICE's and CMS's P(N_ch/N^0),
    ATLAS's distribution of N_ch/N_ch^{5%}).  Per event a one, and the
    anchor's total per simulated event (n_ref / n, set by run_pipeline and
    the toy harness from the record's anchor): a replicate's n_ref is the
    share of the events it keeps (weights.CentralityWeights.anchor)."""
    s = params.get('anchor_nref_per_event')
    if s is None or not float(s) > 0:
        raise ValueError('event_fraction: no anchor (anchor_nref_per_event is set by run_pipeline and the toy '
                         'harness)')
    return {'one': np.ones(container.n_events), 'nref_per_event': float(s)}


def _wrap_event_fraction(data, w):
    """sum of the class weights (importance weights included) over the
    replicate's n_ref."""
    n = len(data['one'])
    return np.array([float(np.sum(w)) / (n * data['nref_per_event'])]) if n else np.array([np.nan])


def prepare_femtoscopy_2d(container, params):
    """Femtoscopy records: the container's per-event HBT pair sums reduced
    to the record's pair type and K_T bins (analysis.hbt.prepare_2d)."""
    from analysis import hbt
    return hbt.prepare_2d(container, params)


def prepare_femtoscopy_3d(container, params):
    """3D: the HBT sums of the record's rapidity window (analysis.hbt.
    prepare_3d); receives the unselected container (selects_species): the
    event plane from the charged grid, <pT> from the pion grids."""
    from analysis import hbt
    return hbt.prepare_3d(container, params)


def _wrap_femtoscopy(data, w):
    from analysis import hbt
    return hbt.core(data, w)


def _wrap_multi_cumulant(data, w):
    from analysis import multi_cumulants
    return multi_cumulants.core(data, w)


# ── linear and mode-coupled flow harmonics (analysis.mode_coupling) ──

def _mode_coupling_settings(params):
    """[k, n, m(, l)], orientations, the windows {name: (eta, pT)}, the POI
    windows per pT bin and the quantity of a mode-coupling record."""
    from analysis.mode_coupling import QUANTITIES, harmonics_ok
    harms = [int(h) for h in (params.get('harmonics') or [])]
    if not harmonics_ok(harms):
        raise ValueError(f"mode coupling: harmonics {harms} must be [k, n, m] (k = n + m) or [k, n, m, l] "
                         "(k = n + m + l)")
    q = params.get('quantity')
    if q not in QUANTITIES:
        raise ValueError(f"mode coupling: quantity {q!r} (one of {', '.join(QUANTITIES)})")
    full = params.get('poi_range') or {}
    f_eta, f_pt = tuple(full.get('eta') or (None, None)), tuple(full.get('pT') or (None, None))
    if None in f_eta or None in f_pt:
        raise ValueError("mode coupling needs kinematic_range eta and pT")
    sr = params.get('subevent_ranges') or {}
    split = ((params.get('flow_reference_raw') or {}).get('subevents')) or {}
    chi_den = params.get('chi_denominator') or 'P4'
    if split:
        # CMS's layout: particle 1 in the record's window, the lower
        # harmonics in two forward subevents (analysis.mode_coupling)
        from analysis.mode_coupling import SPLIT_QUANTITIES
        if sr:
            raise ValueError("mode coupling: particles AB or flow_reference.subevents, not both")
        if sorted(split) != ['A', 'B']:
            raise ValueError("mode coupling: flow_reference.subevents A and B (the lower harmonics' regions)")
        if q not in SPLIT_QUANTITIES:
            raise ValueError(f"mode coupling with flow_reference.subevents: quantity {q!r} (one of "
                             f"{', '.join(SPLIT_QUANTITIES)})")
        if chi_den == 'factorized':
            raise ValueError("mode coupling with flow_reference.subevents: chi_denominator P4 or poi")
        wins = {'P': (f_eta, f_pt)}
        for lab, sub in split.items():
            etas, pt = _mixed_plane_windows({'eta': sub.get('eta'), 'pT': sub.get('pT')}, 'A')
            if len(etas) != 1:
                raise ValueError(f"mode coupling: subevent {lab} needs one eta window")
            wins[lab] = (etas[0], pt)
        orientations = [('A', 'B'), ('B', 'A')]
        xs = ['P']
    elif chi_den == 'poi':
        raise ValueError("mode coupling: chi_denominator poi needs flow_reference.subevents (the split layout)")
    elif sr:
        if sorted(sr) != ['A', 'B']:
            raise ValueError("mode coupling: two subevents A and B (particles: AB)")
        wins = {lab: (tuple(r['eta']), f_pt if None in (r.get('pT') or (None, None)) else tuple(r['pT']))
                for lab, r in sr.items()}
        orientations = [('A', 'B'), ('B', 'A')]
    else:
        wins = {'full': (f_eta, f_pt)}
        orientations = [('full', 'full')]
    if not split:
        xs = sorted({o[0] for o in orientations})
    bins = [tuple(b) for b in (params.get('differential_bins') or [])] \
        if params.get('dimensionality') == 'differential_pT' else []
    poi = []
    for b, (lo, hi) in enumerate(bins):
        names = {}
        for X in xs:
            names[X] = f'{X}#{b}'
            wins[names[X]] = (wins[X][0], (lo, hi))
        poi.append(names)
    return (tuple(harms), orientations, wins, poi, q, chi_den == 'factorized', 'P' if split else None,
            chi_den == 'poi')


def _mode_coupling_data(S, settings):
    from analysis.mode_coupling import event_sums
    harms, orientations, _w, poi, q, factorized, split, chi_poi = settings
    if max(harms) >= S.H:
        raise ValueError(f"mode coupling needs Q_{max(harms)}; the container stores harmonics below {S.H}")
    out = event_sums(S, harms, orientations, poi, poi=split)
    if S.missing:
        print(f"  note: harmonics {sorted(S.missing)} not stored; their coincidence terms dropped")
    out.update(quantity=q, factorized=factorized, n_bins=len(poi), split=split is not None, chi_poi=chi_poi)
    return out


def prepare_mode_coupling_2d(qv, params):
    """Charged species of the boost-invariant container; each window a
    weight per (species, pT bin): the eta-window Jacobian over the plateau
    times the pT share (analysis.flow_pt.CellSums)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis.flow_pt import CellSums
    settings = _mode_coupling_settings(params)
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)                  # (ev, species, pT, h)
    c = Qn[..., 0].real
    windows = {}
    for name, (eta, pt) in settings[2].items():
        jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])[idx, :] / (2.0 * qv.rap_max)
        fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)
        windows[name] = jac * fpt[np.newaxis, :]
    S = CellSums(Qn, c, c, c, windows, qv.nsamples)
    return _mode_coupling_data(S, settings)


def prepare_mode_coupling_3d(grid, params):
    """Unit-weight cells of the charged grid, each window the cells' overlap
    shares (QGridData.window_weights)."""
    from analysis.flow_pt import CellSums
    settings = _mode_coupling_settings(params)
    c = grid.Qn[..., 0].real
    windows = {name: np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
               for name, (eta, pt) in settings[2].items()}
    S = CellSums(grid.Qn, c, c, c, windows, grid.nsamples)
    return _mode_coupling_data(S, settings)


def _wrap_mode_coupling(data, w):
    from analysis import mode_coupling
    return mode_coupling.core(data, w)



# ── symmetry-plane correlations, SP method (analysis.plane_correlations) ──

def _plane_corr_settings(params):
    """[(n, c)], the layout ('two': subevents P, N; 'three': A, B, C) and the
    windows {name: ([(eta_lo, eta_hi), ...], (pT_lo, pT_hi))}."""
    planes = [(int(p['harmonic']), int(p['coefficient'])) for p in (params.get('planes') or [])]
    if len(planes) not in (2, 3) or any(c == 0 for _, c in planes) or sum(n * c for n, c in planes) != 0:
        raise ValueError(f"plane correlation: planes {planes} must be two or three (n, c), c != 0, sum c n = 0")
    layout = 'two' if len(planes) == 2 else 'three'
    subs = params.get('plane_subevents') or {}
    need = ['N', 'P'] if layout == 'two' else ['A', 'B', 'C']
    if sorted(subs) != need:
        raise ValueError(f"plane correlation ({layout} planes): plane_subevents {sorted(subs)} (need {need})")
    pt = tuple((params.get('poi_range') or {}).get('pT') or (None, None))
    pt = (0.0 if pt[0] is None else pt[0], 100.0 if pt[1] is None else pt[1])
    wins = {name: ([(float(r['min']), float(r['max'])) for r in rngs], pt) for name, rngs in subs.items()}
    return planes, layout, wins


def _plane_corr_data(S, settings):
    from analysis import plane_correlations
    planes, layout, _w = settings
    top = max(n for n, _ in planes)
    if top >= S.H:
        raise ValueError(f"plane correlation needs Q_{top}; the container stores harmonics below {S.H}")
    out = plane_correlations.event_terms(S, planes, layout)
    if S.missing:
        print(f"  note: harmonics {sorted(S.missing)} not stored; their coincidence terms dropped")
    out.update(planes=planes, layout=layout)
    return out


def prepare_plane_corr_2d(qv, params):
    """Charged species of the boost-invariant container; each subevent a
    weight per (species, pT bin): its eta windows' Jacobians over the plateau
    times the pT share (analysis.flow_pt.CellSums)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis.flow_pt import CellSums
    settings = _plane_corr_settings(params)
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)                  # (ev, species, pT, h)
    c = Qn[..., 0].real
    windows = {}
    for name, (etas, pt) in settings[2].items():
        jac = sum(_make_jacobian_list(qv.pt_centers, qv.masses, lo, hi)[idx, :] for lo, hi in etas) \
            / (2.0 * qv.rap_max)
        fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)
        windows[name] = jac * fpt[np.newaxis, :]
    return _plane_corr_data(CellSums(Qn, c, c, c, windows, qv.nsamples), settings)


def prepare_plane_corr_3d(grid, params):
    """Unit-weight cells of the charged grid; each subevent the cells' overlap
    shares summed over its eta windows (QGridData.window_weights)."""
    from analysis.flow_pt import CellSums
    settings = _plane_corr_settings(params)
    c = grid.Qn[..., 0].real
    windows = {name: sum(np.asarray(grid.window_weights(lo, hi, pt[0], pt[1], fractional=True), dtype=float)
                         for lo, hi in etas)
               for name, (etas, pt) in settings[2].items()}
    return _plane_corr_data(CellSums(grid.Qn, c, c, c, windows, grid.nsamples), settings)


def _wrap_plane_corr(data, w):
    from analysis import plane_correlations
    return plane_correlations.core(data, w)


# ── symmetry-plane correlations, Gaussian Estimator (ALICE; one window) ──

def _plane_corr_ge_planes(params):
    planes = [(int(p['harmonic']), int(p['coefficient'])) for p in (params.get('planes') or [])]
    if len(planes) < 2 or any(c == 0 or n < 1 for n, c in planes) or sum(n * c for n, c in planes) != 0 \
            or len({n for n, _ in planes}) != len(planes):
        raise ValueError(f"plane correlation (GE): planes {planes} must be two or more distinct (n, c), c != 0, "
                         "sum c n = 0")
    return planes


def _plane_corr_ge_data(S, planes):
    from analysis import plane_correlations
    top = max(n for n, _ in planes)
    if top >= S.H:
        raise ValueError(f"plane correlation needs Q_{top}; the container stores harmonics below {S.H}")
    out = plane_correlations.ge_terms(S, planes)
    if S.missing:
        print(f"  note: harmonics {sorted(S.missing)} not stored; their coincidence terms dropped")
    return out


def _poi_window(params):
    full = params.get('poi_range') or {}
    eta, pt = tuple(full.get('eta') or (None, None)), tuple(full.get('pT') or (None, None))
    if None in eta or None in pt:
        raise ValueError("plane correlation (GE) needs kinematic_range eta and pT")
    return eta, pt


def prepare_plane_corr_ge_2d(qv, params):
    """Charged species of the boost-invariant container, the record's window
    a weight per (species, pT bin): the eta-window Jacobian over the plateau
    times the pT share (analysis.flow_pt.CellSums)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis.flow_pt import CellSums
    planes = _plane_corr_ge_planes(params)
    eta, pt = _poi_window(params)
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)                  # (ev, species, pT, h)
    c = Qn[..., 0].real
    jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])[idx, :] / (2.0 * qv.rap_max)
    fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)
    win = jac * fpt[np.newaxis, :]
    m = win > 0     # the window's cells only: hundreds of power sums
    S = CellSums(Qn[:, m], c[:, m], c[:, m], c[:, m], {'full': win[m]}, qv.nsamples)
    return _plane_corr_ge_data(S, planes)


def prepare_plane_corr_ge_3d(grid, params):
    """Unit-weight cells of the charged grid, the record's window the cells'
    overlap shares (QGridData.window_weights)."""
    from analysis.flow_pt import CellSums
    planes = _plane_corr_ge_planes(params)
    eta, pt = _poi_window(params)
    win = np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
    m = win > 0     # the window's cells only (a copy of a few percent of the grid): hundreds of power sums
    Qn = grid.Qn[:, m]
    c = Qn[..., 0].real
    return _plane_corr_ge_data(CellSums(Qn, c, c, c, {'full': win[m]}, grid.nsamples), planes)


def _wrap_plane_corr_ge(data, w):
    from analysis import plane_correlations
    return plane_correlations.core_ge(data, w)

# ── pT-dependent flow-vector fluctuations (analysis.flow_vector_fluct) ──

def _fvf_settings(params):
    """n, the quantity, the windows {name: (eta, pT)} and the number of POI
    bins of a pT_flow_vector_fluctuations record."""
    from analysis.flow_vector_fluct import QUANTITIES, needs
    harms = [int(h) for h in (params.get('harmonics') or [])]
    if len(harms) != 1 or harms[0] < 1:
        raise ValueError(f"flow-vector fluctuations: one harmonic, not {harms}")
    q = params.get('quantity')
    if q not in QUANTITIES:
        raise ValueError(f"flow-vector fluctuations: quantity {q!r} (one of {', '.join(QUANTITIES)})")
    ref_pt = params.get('flow_reference_pT')
    if not ref_pt:
        raise ValueError("flow-vector fluctuations need flow_reference.pT (the reference particles)")
    bins = [tuple(b) for b in (params.get('differential_bins') or [])]
    if params.get('dimensionality') != 'differential_pT' or not bins:
        raise ValueError("flow-vector fluctuations: differential_pT with POI bins")
    wins = {}
    need = needs(q)
    if 'two' in need or 'trigger' in need:
        sr = params.get('subevent_ranges') or {}
        if sorted(sr) != ['A', 'B']:
            raise ValueError("flow-vector fluctuations: two-particle subevents A and B (particles: AB)")
        trig = params.get('trigger_pT')
        if 'trigger' in need and not trig:
            raise ValueError("factorization ratio r_n needs trigger_pT")
        for lab, r in sr.items():
            eta = tuple(r['eta'])
            wins[lab] = (eta, tuple(ref_pt))
            for b, pt in enumerate(bins):
                wins[f'{lab}#{b}'] = (eta, pt)
            if trig:
                wins[f'{lab}#t'] = (eta, tuple(trig))
    if 'four' in need:
        fs = params.get('four_particle_subevents') or {}
        if sorted(fs) != ['A', 'B']:
            raise ValueError("flow-vector fluctuations: four_particle_subevents A and B")
        for lab, new in (('A', 'C'), ('B', 'D')):
            eta = (float(fs[lab]['eta']['min']), float(fs[lab]['eta']['max']))
            wins[new] = (eta, tuple(ref_pt))
            for b, pt in enumerate(bins):
                wins[f'{new}#{b}'] = (eta, pt)
    return harms[0], q, wins, len(bins)


def _fvf_data(S, settings):
    from analysis.flow_vector_fluct import event_sums
    n, q, _w, n_bins = settings
    if 2 * n >= S.H:
        print(f"  note: Q_{2 * n} not stored; the coincidence terms of the four-particle sums that need it are "
              "dropped")
    out = event_sums(S, n, q, n_bins)
    out.update(quantity=q, n_bins=n_bins)
    return out


def prepare_fvf_2d(qv, params):
    """Charged species of the boost-invariant container; each window a
    weight per (species, pT bin): the eta-window Jacobian over the plateau
    times the pT share (analysis.flow_pt.CellSums)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis.flow_pt import CellSums
    settings = _fvf_settings(params)
    if settings[0] >= qv.Qn.shape[2]:
        raise ValueError(f"flow-vector fluctuations of n = {settings[0]}: harmonic not stored")
    idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
    Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)                  # (ev, species, pT, h)
    c = Qn[..., 0].real
    windows = {}
    for name, (eta, pt) in settings[2].items():
        jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])[idx, :] / (2.0 * qv.rap_max)
        fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)
        windows[name] = jac * fpt[np.newaxis, :]
    return _fvf_data(CellSums(Qn, c, c, c, windows, qv.nsamples), settings)


def prepare_fvf_3d(grid, params):
    """Unit-weight cells of the charged grid, each window the cells' overlap
    shares (QGridData.window_weights)."""
    from analysis.flow_pt import CellSums
    settings = _fvf_settings(params)
    if settings[0] >= grid.Qn.shape[-1]:
        raise ValueError(f"flow-vector fluctuations of n = {settings[0]}: harmonic not stored")
    c = grid.Qn[..., 0].real
    windows = {name: np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
               for name, (eta, pt) in settings[2].items()}
    return _fvf_data(CellSums(grid.Qn, c, c, c, windows, grid.nsamples), settings)


def _wrap_fvf(data, w):
    from analysis import flow_vector_fluct
    return flow_vector_fluct.core(data, w)


# ── flow relative to a lower-order plane (analysis.mixed_plane) ──

def _mixed_plane_windows(fr, key):
    """[(eta_lo, eta_hi)], (pT_lo, pT_hi) of a flow_reference subevent."""
    sub = fr if key == 'A' else (fr.get('resolution_subevents') or {}).get(key) or {}
    etas = sub.get('eta')
    if isinstance(etas, dict):
        etas = [etas]
    if not etas:
        raise ValueError(f"flow relative to a lower-order plane: subevent {key} has no eta window")
    pt = sub.get('pT') or {}
    return ([(float(e['min']), float(e['max'])) for e in etas],
            (float(pt.get('min', 0.0)), float(pt.get('max', 100.0))))


def prepare_vn_mixed_plane_2d(qv, params):
    raise ValueError("flow relative to a forward lower-order plane needs a 3D container (a boost-invariant "
                     "container has no longitudinal structure)")


def prepare_vn_mixed_plane_3d(container, params):
    """POI from the record's species grid (y or eta window per pT cell,
    fractional; analysis.pipeline_dispatch._poi_cell_weights), subevents A
    (the plane), B, C (the resolution) from the charged grid; distinct
    k-tuples of each subevent (analysis.flow_pt.CellSums)."""
    from analysis.flow_pt import CellSums, distinct
    fr = params.get('flow_reference_raw') or {}
    n, m = int(params.get('harmonic')), int(fr.get('harmonic'))
    if m < 1 or n % m:
        raise ValueError(f"v_{n} relative to the order-{m} plane: m must divide n")
    k = n // m
    pid = _poi_species(params)
    poi = _unit_weights(container.select(pid))
    ref = _unit_weights(container.select({'species': 'charged'}))
    if n >= poi.Qn.shape[-1] or n >= ref.Qn.shape[-1]:
        raise ValueError(f"v_{n}{{Psi_{m}}}: harmonic {n} not stored")
    single = params.get('single_range') or {}
    var = params.get('differential_var') if params.get('dimensionality') != 'integrated' else None
    bins = params.get('differential_bins') or []
    y_win = single.get('y')
    base_var, base = ('y', y_win) if y_win and None not in tuple(y_win) else ('eta', single.get('eta'))
    pt_full = single.get('pT') or (0.0, 100.0)
    windows = []
    if var == 'pT':
        windows = [(base_var, base, tuple(b)) for b in bins]
    elif var in ('y', 'eta'):
        windows = [(var, tuple(b), pt_full) for b in bins]
    else:
        windows = [(base_var, base, pt_full)]
    if base_var == 'y' or var == 'y':
        if getattr(poi, 'mass', None) is None:
            raise ValueError("a rapidity window needs an identified species with a mass")
    wins = {}
    for key in ('A', 'B', 'C'):
        etas, pt = _mixed_plane_windows(fr, key)
        wins[key] = sum(np.asarray(ref.window_weights(lo, hi, pt[0], pt[1], fractional=True), float)
                        for lo, hi in etas)
    S = CellSums(ref.Qn, ref.Qn[..., 0].real, None, None, wins, ref.nsamples)
    a_lo = min(lo for lo, _ in _mixed_plane_windows(fr, 'A')[0])
    a_hi = max(hi for _, hi in _mixed_plane_windows(fr, 'A')[0])

    def disjoint_from_a(v, lo, hi, W):
        """The POI window shares no particle with subevent A: by cells on a
        common grid, else by sign (|eta| >= |y|: a y window on one side of 0
        stays there in eta)."""
        if not _poi_within_charged(container, pid):
            return True
        if W.shape == wins['A'].shape:
            return not np.any((W > 0) & (wins['A'] > 0))
        if v == 'y':
            return (hi <= 0.0 and a_lo >= 0.0) or (lo >= 0.0 and a_hi <= 0.0)
        return hi <= a_lo or lo >= a_hi

    def dsum(X):
        return distinct(S, [(X, m, 0)] * k), np.real(distinct(S, [(X, 0, 0)] * k))
    D, P = {}, {}
    for X in ('A', 'B', 'C'):
        D[X], P[X] = dsum(X)
    num, cnt = [], []
    for v, (lo, hi), pt in windows:
        W = _poi_cell_weights(poi, v, lo, hi, pt, params.get('momentum_range'),
                              single.get('eta') if v == 'y' else None)
        if not disjoint_from_a(v, lo, hi, W):
            raise ValueError("the particles of interest may share particles with the plane's subevent A")
        a = poi._weighted(W)
        num.append(np.real(a[:, n] * np.conj(D['A'])))
        cnt.append(a[:, 0].real * P['A'])
    return {'num': np.stack(num, axis=1), 'cnt': np.stack(cnt, axis=1),
            'ab': np.real(D['A'] * np.conj(D['B'])), 'cab': P['A'] * P['B'],
            'ac': np.real(D['A'] * np.conj(D['C'])), 'cac': P['A'] * P['C'],
            'bc': np.real(D['B'] * np.conj(D['C'])), 'cbc': P['B'] * P['C']}


def _wrap_vn_mixed_plane(data, w):
    from analysis import mixed_plane
    return mixed_plane.core(data, w)


# ── eta-differential flow with side-dependent references; decorrelation (analysis.eta_regions) ──

def _eta_region_cellsums(container, kind, windows):
    """CellSums of the charged particles with the named windows {name: ([(eta_lo,
    eta_hi)], (pT_lo, pT_hi))}: 2D Jacobian x pT share per (species, pT
    cell), 3D cell overlap shares."""
    from analysis.flow_pt import CellSums
    if kind == '2d':
        from analysis.qvector import _overlap_fractions, _pt_squared
        qv = container
        idx = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
        Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)
        c = Qn[..., 0].real
        W = {}
        for name, (etas, pt) in windows.items():
            jac = sum(_make_jacobian_list(qv.pt_centers, qv.masses, lo, hi)[idx, :] for lo, hi in etas) \
                / (2.0 * qv.rap_max)
            fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)
            W[name] = jac * fpt[np.newaxis, :]
        return CellSums(Qn, c, None, None, W, qv.nsamples)
    grid = _unit_weights(container)
    W = {name: sum(np.asarray(grid.window_weights(lo, hi, pt[0], pt[1], fractional=True), float)
                   for lo, hi in etas) for name, (etas, pt) in windows.items()}
    return CellSums(grid.Qn, grid.Qn[..., 0].real, None, None, W, grid.nsamples)


def _segment_for_bin(fr, lo, hi):
    """The flow_reference segment whose applies_to_eta contains the bin."""
    for seg in fr.get('segments') or []:
        a = seg.get('applies_to_eta') or {}
        if float(a.get('min', -1e9)) <= lo and hi <= float(a.get('max', 1e9)):
            return seg
    raise ValueError(f"no flow_reference segment applies to the eta bin [{lo}, {hi}]")


def _windows_of(spec, default_pt):
    etas = spec if isinstance(spec, list) else (spec.get('eta') or [])
    pt = (spec.get('pT') if isinstance(spec, dict) else None) or {}
    return ([(float(e['min']), float(e['max'])) for e in etas],
            (float(pt.get('min', default_pt[0])), float(pt.get('max', default_pt[1]))))


def _prepare_vn2_partner(kind):
    def prepare(container, params):
        """v'_n(eta): POI per bin, the reference Y of its side and the
        partner X (analysis.eta_regions.core_vn2)."""
        from analysis.flow_pt import distinct
        n = int(params.get('harmonic', 2))
        fr = params.get('flow_reference_raw') or {}
        bins = params.get('differential_bins') or []
        pt = (params.get('single_range') or {}).get('pT') or (0.0, 100.0)
        windows, per_bin = {}, []
        for b, (lo, hi) in enumerate(bins):
            seg = _segment_for_bin(fr, lo, hi)
            y = _windows_of(seg, (0.0, 100.0))
            x = _windows_of({'eta': seg.get('partner'), 'pT': seg.get('partner_pT') or seg.get('pT')}, (0.0, 100.0))
            ky, kx = f'Y{y}', f'X{x}'
            windows[f'P{b}'] = ([(lo, hi)], tuple(pt))
            windows[ky], windows[kx] = y, x
            per_bin.append((f'P{b}', ky, kx))
        S = _eta_region_cellsums(container, kind, windows)
        if n >= S.H:
            raise ValueError(f"v_{n}(eta): harmonic {n} not stored")
        cols = {k: [] for k in ('num', 'cnt', 'xy', 'cxy')}
        for p, y, x in per_bin:
            cols['num'].append(np.real(distinct(S, [(p, n, 0), (y, -n, 0)])))
            cols['cnt'].append(np.real(distinct(S, [(p, 0, 0), (y, 0, 0)])))
            cols['xy'].append(np.real(distinct(S, [(x, n, 0), (y, -n, 0)])))
            cols['cxy'].append(np.real(distinct(S, [(x, 0, 0), (y, 0, 0)])))
        return {k: np.stack(v, axis=1) for k, v in cols.items()}
    prepare.__name__ = f'prepare_vn2_partner_{kind}'
    return prepare


# A 2D container is boost-invariant: every eta window holds the same
# particles' distribution, so r_{n|n} = 1 and T_n = 0 identically.  Refused,
# so that a constant with zero error never enters a comparison or an
# emulator as a model result (until November 2026 they were computed).
_NO_LONGITUDINAL = ("{} needs a 3D container: a boost-invariant (2D) container has no longitudinal "
                    "decorrelation, so it would give {} identically")


def _prepare_rnn(kind):
    def prepare(container, params):
        """r_{n|n}(eta) per |eta| bin, the reference at +-|eta_ref| (both
        orientations pooled; analysis.eta_regions.core_rnn)."""
        if kind == '2d':
            raise ValueError(_NO_LONGITUDINAL.format("r_{n|n}(eta)", "1"))
        from analysis.flow_pt import distinct
        harms = [int(h) for h in (params.get('harmonics') or [])]
        if len(harms) != 1:
            raise ValueError("r_{n|n}: one harmonic")
        n = harms[0]
        ref = params.get('decorrelation_reference') or {}
        r_eta = ref.get('eta') or {}
        r_lo, r_hi = float(r_eta['min']), float(r_eta['max'])
        r_pt = ref.get('pT') or {}
        r_pt = (float(r_pt.get('min', 0.0)), float(r_pt.get('max', 100.0)))
        bins = params.get('differential_bins') or []
        pt = (params.get('single_range') or {}).get('pT') or (0.0, 100.0)
        if any(lo < 0 for lo, _ in bins):
            raise ValueError("r_{n|n}: bins in |eta| (non-negative)")
        windows = {'Yneg': ([(-r_hi, -r_lo)], r_pt), 'Ypos': ([(r_lo, r_hi)], r_pt)}
        for b, (lo, hi) in enumerate(bins):
            windows[f'P+{b}'] = ([(lo, hi)], tuple(pt))
            windows[f'P-{b}'] = ([(-hi, -lo)], tuple(pt))
        S = _eta_region_cellsums(container, kind, windows)
        if n >= S.H:
            raise ValueError(f"r_{{{n}|{n}}}: harmonic {n} not stored")
        cols = {k: [] for k in ('opp', 'copp', 'same', 'csame')}

        def pair(p, y):
            return np.real(distinct(S, [(p, n, 0), (y, -n, 0)])), np.real(distinct(S, [(p, 0, 0), (y, 0, 0)]))
        for b in range(len(bins)):
            o1, c1 = pair(f'P+{b}', 'Yneg')
            o2, c2 = pair(f'P-{b}', 'Ypos')
            s1, d1 = pair(f'P-{b}', 'Yneg')
            s2, d2 = pair(f'P+{b}', 'Ypos')
            cols['opp'].append(o1 + o2)
            cols['copp'].append(c1 + c2)
            cols['same'].append(s1 + s2)
            cols['csame'].append(d1 + d2)
        return {k: np.stack(v, axis=1) for k, v in cols.items()}
    prepare.__name__ = f'prepare_rnn_{kind}'
    return prepare


def _prepare_tn(kind):
    def prepare(container, params):
        """T_n{ba; dc} (analysis.eta_regions.core_tn): a, d the
        decorrelation reference at -|eta_ref| and +|eta_ref|, b, c the
        record's |eta| window at negative and positive eta."""
        if kind == '2d':
            raise ValueError(_NO_LONGITUDINAL.format("T_n", "0"))
        from analysis.eta_regions import TN_TERMS
        from analysis.flow_pt import distinct
        harms = [int(h) for h in (params.get('harmonics') or [])]
        if len(harms) != 1:
            raise ValueError("T_n: one harmonic")
        n = harms[0]
        ref = params.get('decorrelation_reference') or {}
        r_eta = ref.get('eta') or {}
        r_lo, r_hi = float(r_eta['min']), float(r_eta['max'])
        r_pt = ref.get('pT') or {}
        r_pt = (float(r_pt.get('min', 0.0)), float(r_pt.get('max', 100.0)))
        single = params.get('single_range') or {}
        eta, pt = single.get('eta'), tuple(single.get('pT') or (0.0, 100.0))
        if not eta or None in tuple(eta) or float(eta[0]) < 0 or r_lo < 0:
            raise ValueError("T_n: kinematic_range.eta and decorrelation_reference.eta in |eta| (non-negative)")
        lo, hi = float(eta[0]), float(eta[1])
        if r_lo < hi:
            raise ValueError("T_n: the reference windows must lie beyond the record's |eta| window")
        windows = {'a': ([(-r_hi, -r_lo)], r_pt), 'b': ([(-hi, -lo)], pt),
                   'c': ([(lo, hi)], pt), 'd': ([(r_lo, r_hi)], r_pt)}
        S = _eta_region_cellsums(container, kind, windows)
        if n >= S.H:
            raise ValueError(f"T_{n}: harmonic {n} not stored")
        members = {'f1': (('b', n), ('c', n), ('a', -n), ('d', -n)),
                   'f2': (('b', n), ('c', -n), ('a', -n), ('d', n)),
                   'bd': (('b', n), ('d', -n)), 'ac': (('a', n), ('c', -n)),
                   'ad': (('a', n), ('d', -n)), 'bc': (('b', n), ('c', -n)),
                   'ba': (('b', n), ('a', -n)), 'dc': (('d', n), ('c', -n))}
        out, counts = {}, {}
        for k in TN_TERMS:
            m = members[k]
            out[k] = np.real(distinct(S, [(x, h, 0) for x, h in m]))[:, None]
            key = tuple(sorted(x for x, _ in m))
            if key not in counts:
                counts[key] = np.real(distinct(S, [(x, 0, 0) for x in key]))[:, None]
            out['c' + k] = counts[key]
        if S.missing:       # 2D only: disjoint 3D windows have no coincidences
            print(f"  note: harmonics {sorted(S.missing)} not stored; their coincidence terms dropped")
        return out
    prepare.__name__ = f'prepare_tn_{kind}'
    return prepare


def _wrap_tn(data, w):
    from analysis.eta_regions import core_tn
    return core_tn(data, w)


def _wrap_vn2_partner(data, w):
    from analysis.eta_regions import core_vn2
    return core_vn2(data, w)


def _wrap_rnn(data, w):
    from analysis.eta_regions import core_rnn
    return core_rnn(data, w)


# ── two-particle correlation in bins of the pair Delta eta (STAR 1414638) ──

def _prepare_pair_deta(kind):
    def prepare(container, params):
        """<cos n(phi_1 - phi_2)> over the distinct charged pairs of the
        record's window whose |Delta eta| lies in each bin (STAR's
        v_n^2{2}(Delta eta), stated squared: cumulant_combination square),
        events weighted by their pairs in the bin.  3D: the pairs of eta
        cells i, j weighted by the fraction of their particle pairs in the
        bin (QGridData.pair_deta_fractions, uniform within cells: structure
        finer than a cell is not resolved), self-pairs removed (each
        particle's squared window weight).  2D (boost-invariant): every bin
        the window's distinct-pair correlation, flat in Delta eta (a pair
        gap on 2D removes only self-pairs too).  Returns N, D (n_events,
        n_bins) of the record's harmonic."""
        n = int(params.get('harmonic', 2))
        bins = [(float(lo), float(hi)) for lo, hi in (params.get('differential_bins') or [])]
        if not bins:
            raise ValueError("pair Delta eta: kinematic_range.delta_eta bins")
        single = params.get('single_range') or {}
        eta, pt = tuple(single.get('eta') or (-1.0, 1.0)), tuple(single.get('pT') or (0.0, 100.0))
        if kind == '2d':
            p = dict(params, dimensionality='integrated', differential_var=None, differential_bins=[],
                     particle_id={'species': 'charged'})
            data = prepare_cumulant_poi_2d(container, p, 2)
            if n > data['N2'].shape[1]:
                raise ValueError(f"pair Delta eta: harmonic {n} not stored")
            N = np.repeat(np.real(np.asarray(data['N2'])[:, n - 1])[:, None], len(bins), axis=1)
            D = np.repeat(np.real(np.asarray(data['D2']))[:, None], len(bins), axis=1)
            return {'N': N, 'D': D}
        ref = _unit_weights(container.select({'species': 'charged'}))
        if n >= ref.Qn.shape[-1]:
            raise ValueError(f"pair Delta eta: harmonic {n} not stored")
        W = ref.window_weights(eta[0], eta[1], pt[0], pt[1])
        R = _row_sums(ref, W)
        M, Q = R[..., 0].real, R[..., n]
        M2 = _row_sums(ref, W * W)[..., 0].real            # sum of squared weights: self-pairs
        N, D = [], []
        for lo, hi in bins:
            F = ref.pair_deta_fractions(lo, hi)
            fd = np.diag(F)
            N.append(np.real(np.einsum('ei,ei->e', Q, np.conj(Q) @ F.T)) - M2 @ fd)
            D.append(np.einsum('ei,ei->e', M, M @ F.T) - M2 @ fd)
        return {'N': np.stack(N, axis=1), 'D': np.stack(D, axis=1)}
    prepare.__name__ = f'prepare_pair_deta_{kind}'
    return prepare


def _wrap_pair_deta(data, w):
    """Per Delta eta bin: sum_ev w N / sum_ev w D (events weighted by their
    pairs in the bin); a bin without pairs gives NaN."""
    w = np.asarray(w, dtype=float)
    num, den = w @ data['N'], w @ data['D']
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


# ── flow from three sets of two-particle correlations, 3x2PC (analysis.three_sub_2pc) ──

def _poi_windows_of(params):
    """[(var, (lo, hi), (pT_lo, pT_hi))] per POI bin (or the one window) of a
    flow_vn record: pT bins in its y or eta window, or y / eta bins."""
    single = params.get('single_range') or {}
    var = params.get('differential_var') if params.get('dimensionality') != 'integrated' else None
    bins = [tuple(b) for b in (params.get('differential_bins') or [])]
    y_win = single.get('y')
    base_var, base = ('y', tuple(y_win)) if y_win and None not in tuple(y_win) else ('eta', single.get('eta'))
    pt_full = tuple(single.get('pT') or (0.0, 100.0))
    if var == 'pT':
        return [(base_var, base, b) for b in bins]
    if var in ('y', 'eta'):
        return [(var, b, pt_full) for b in bins]
    return [(base_var, base, pt_full)]


def _3x2pc_refs(params):
    fr = params.get('flow_reference_raw') or {}
    subs = fr.get('subevents') or {}
    if sorted(subs) != ['B', 'C']:
        raise ValueError("3x2PC: flow_reference.subevents B and C (the two reference regions)")
    return {k: _mixed_plane_windows({'eta': v.get('eta'), 'pT': v.get('pT')}, 'A') for k, v in subs.items()}


def prepare_vn_3x2pc_2d(qv, params):
    """POI of the record's species (2D species axis: its eta-window Jacobian,
    or the flat-y share of a rapidity window, times the pT share) and charged
    references B, C; distinct pairs (analysis.flow_pt.CellSums)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis.flow_pt import CellSums, distinct
    n = int(params.get('harmonic', 2))
    refs = _3x2pc_refs(params)
    pdg_ids = getattr(qv, 'pdg_ids', None)
    ch_idx = list(charged_species_indices(pdg_ids)[0])
    pid = _poi_species(params)
    if is_charged(pid.get('species')):
        p_idx = ch_idx
    else:
        p_idx, _cf, found = _get_species_selection(pid, qv)
        if not found:
            raise ValueError(f"species {pid.get('species')!r} not in the container")
        p_idx = list(range(qv.Qn.shape[1])) if p_idx is None else list(p_idx)
    idx = sorted(set(ch_idx) | set(p_idx))
    pos = {s: i for i, s in enumerate(idx)}
    Qn = np.moveaxis(qv.Qn[:, idx], 2, -1)
    if n >= Qn.shape[-1]:
        raise ValueError(f"3x2PC v_{n}: harmonic not stored")
    c = Qn[..., 0].real

    def pt_share(lo, hi):
        return np.asarray(_overlap_fractions(qv.pt_bin_edges, lo, hi, _pt_squared), dtype=float)[np.newaxis, :]

    def eta_w(windows, species):
        jac = sum(_make_jacobian_list(qv.pt_centers, qv.masses, lo, hi)[idx, :] for lo, hi in windows) \
            / (2.0 * qv.rap_max)
        mask = np.zeros((len(idx), 1))
        mask[[pos[s] for s in species]] = 1.0
        return jac * mask
    W = {}
    for k, (etas, pt) in refs.items():
        W[k] = eta_w(etas, ch_idx) * pt_share(*pt)
    for b, (v, (lo, hi), pt) in enumerate(_poi_windows_of(params)):
        if v == 'y':
            share = max(0.0, min(hi, qv.rap_max) - max(lo, -qv.rap_max)) / (2.0 * qv.rap_max)
            mask = np.zeros((len(idx), 1))
            mask[[pos[s] for s in p_idx]] = share
            W[f'P{b}'] = mask * pt_share(*pt)
        else:
            W[f'P{b}'] = eta_w([(lo, hi)], p_idx) * pt_share(*pt)
    S = CellSums(Qn, c, None, None, W, qv.nsamples)
    return _3x2pc_sums(S, n, len(W) - 2, distinct)


def _3x2pc_sums(S, n, nb, distinct):
    def corr(x, y):
        return (np.real(distinct(S, [(x, n, 0), (y, -n, 0)])), np.real(distinct(S, [(x, 0, 0), (y, 0, 0)])))
    out = {'ab': [], 'cab': [], 'ac': [], 'cac': []}
    for b in range(nb):
        for k, ref in (('ab', 'B'), ('ac', 'C')):
            num, cnt = corr(f'P{b}', ref)
            out[k].append(num)
            out['c' + k].append(cnt)
    res = {k: np.stack(v, axis=1) for k, v in out.items()}
    res['bc'], res['cbc'] = corr('B', 'C')
    return res


def prepare_vn_3x2pc_3d(container, params):
    """POI from the record's species grid (y or eta window per pT cell,
    _poi_cell_weights), references B, C from the charged grid; a POI that
    may share particles with B or C is refused."""
    from analysis.flow_pt import CellSums
    n = int(params.get('harmonic', 2))
    refs = _3x2pc_refs(params)
    pid = _poi_species(params)
    poi = _unit_weights(container.select(pid))
    ref = _unit_weights(container.select({'species': 'charged'}))
    if n >= poi.Qn.shape[-1] or n >= ref.Qn.shape[-1]:
        raise ValueError(f"3x2PC v_{n}: harmonic not stored")
    W = {k: sum(np.asarray(ref.window_weights(lo, hi, pt[0], pt[1], fractional=True), float) for lo, hi in etas)
         for k, (etas, pt) in refs.items()}
    S = CellSums(ref.Qn, ref.Qn[..., 0].real, None, None, W, ref.nsamples)
    q = {k: S(n, [k]) for k in W}
    m = {k: np.real(S(0, [k])) for k in W}
    if np.any((W['B'] > 0) & (W['C'] > 0)):
        raise ValueError("3x2PC: the reference regions B and C overlap")
    single = params.get('single_range') or {}
    within = _poi_within_charged(container, pid)
    out = {'ab': [], 'cab': [], 'ac': [], 'cac': []}
    for v, (lo, hi), pt in _poi_windows_of(params):
        Wp = _poi_cell_weights(poi, v, lo, hi, pt, params.get('momentum_range'),
                               single.get('eta') if v == 'y' else None)
        for k in ('B', 'C'):
            etas = refs[k][0]
            if within and (np.any((Wp > 0) & (W[k] > 0)) if Wp.shape == W[k].shape else
                           any(not (hi <= a or lo >= b_) for a, b_ in etas)):
                raise ValueError(f"3x2PC: the particles of interest may share particles with reference {k}")
        a = poi._weighted(Wp)
        for key, k in (('ab', 'B'), ('ac', 'C')):
            out[key].append(np.real(a[:, n] * np.conj(q[k])))
            out['c' + key].append(a[:, 0].real * m[k])
    res = {k: np.stack(v, axis=1) for k, v in out.items()}
    res['bc'] = np.real(q['B'] * np.conj(q['C']))
    res['cbc'] = m['B'] * m['C']
    return res


def _wrap_vn_3x2pc(data, w):
    from analysis import three_sub_2pc
    return three_sub_2pc.core(data, w)


# ── radial flow: v0, v0(pT), normalized covariance (analysis.radial_flow) ──

def _radial_flow_settings(params):
    sr = params.get('subevent_ranges') or {}
    if sorted(sr) != ['A', 'B']:
        raise ValueError("radial_flow needs subevents A and B")
    spec = params.get('poi_range', {}).get('pT') or (None, None)
    ref = params.get('reference_pT')
    if spec[0] is None or spec[1] is None or not ref:
        raise ValueError("radial_flow needs kinematic_range.pT and reference_pT")
    bins = [tuple(b) for b in (params.get('differential_bins') or [])] \
        if params.get('dimensionality') == 'differential_pT' else []
    mb = params.get('multiplicity_baseline') or None
    return sr, tuple(spec), tuple(ref), bins, mb


def _radial_flow_data(comp, params, mb):
    comp['quantity'] = params.get('quantity')
    comp['use_multiplicity'] = mb is not None
    return comp


def prepare_radial_flow_3d(grid, params):
    """Unit-weight cells of the charged grid: eta-window fractions per
    subevent, pT-range fractions (uniform in pT^2) per range and bin."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis import radial_flow
    sr, spec, ref, bins, mb = _radial_flow_settings(params)
    if getattr(grid, 'pt_integrated', False):
        raise ValueError("radial_flow needs pT-binned grids")
    if getattr(grid, 'rapidity_binned', False):
        raise ValueError("radial_flow on a rapidity-binned grid is not implemented")
    n_ev, n_eta, n_pt = grid.Qn.shape[:3]
    c = grid.Qn[..., 0].real
    mids = 0.5 * (grid.pt_edges[:-1] + grid.pt_edges[1:])
    s1 = grid.sum_pt if getattr(grid, 'sum_pt', None) is not None else c * mids
    s2 = grid.sum_pt2 if getattr(grid, 'sum_pt2', None) is not None else c * mids ** 2

    def eta_w(windows):
        fe = sum(_overlap_fractions(grid.eta_edges, lo, hi) for lo, hi in windows)
        return np.repeat(fe, n_pt)[None, :]

    def pt_f(lo, hi):
        return np.tile(_overlap_fractions(grid.pt_edges, lo, hi, _pt_squared), n_eta)

    W = {X: eta_w([sr[X]['eta']]) for X in 'AB'}
    F = {'spec': pt_f(*spec), 'ref': pt_f(*ref)}
    Wm = Fm = None
    if mb:
        Wm = eta_w([(e['min'], e['max']) for e in mb['eta']])
        mpt = mb.get('pT') or {}
        Fm = pt_f(mpt.get('min', spec[0]), mpt.get('max', spec[1]))
    K = n_eta * n_pt
    comp = radial_flow.components(c.reshape(n_ev, K), s1.reshape(n_ev, K), s2.reshape(n_ev, K), W, F,
                                  [pt_f(lo, hi) for lo, hi in bins], Wm, Fm)
    return _radial_flow_data(comp, params, mb)


def prepare_radial_flow_2d(qv, params):
    """Charged species of the boost-invariant container: each subevent
    weights a particle by its window's Jacobian (2 rap_max nsamples per
    event), so every particle is in both subevents and the core removes
    its pairs with itself.  Charge factors cancel (every term is a ratio)."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    from analysis import radial_flow
    sr, spec, ref, bins, mb = _radial_flow_settings(params)
    idx, _cf = charged_species_indices(getattr(qv, 'pdg_ids', None))
    idx = list(idx)
    n_ev, n_pt = qv.n_events, qv.Qn.shape[3]
    counts = qv.Qn[:, :, 0, :].real
    c = counts[:, idx, :]
    mids = 0.5 * (qv.pt_bin_edges[:-1] + qv.pt_bin_edges[1:])
    s1 = (qv.sum_pt if getattr(qv, 'sum_pt', None) is not None else counts * mids)[:, idx, :]
    s2 = (qv.sum_pt2 if getattr(qv, 'sum_pt2', None) is not None else counts * mids ** 2)[:, idx, :]
    norm = (2.0 * qv.rap_max * qv.nsamples)[:, None]
    K = len(idx) * n_pt

    def eta_w(windows):
        jac = sum(_make_jacobian_list(qv.pt_centers, qv.masses, lo, hi) for lo, hi in windows)
        return jac[idx, :].reshape(1, K) / norm

    def pt_f(lo, hi):
        return np.tile(_overlap_fractions(qv.pt_bin_edges, lo, hi, _pt_squared), len(idx))

    W = {X: eta_w([sr[X]['eta']]) for X in 'AB'}
    F = {'spec': pt_f(*spec), 'ref': pt_f(*ref)}
    Wm = Fm = None
    if mb:
        Wm = eta_w([(e['min'], e['max']) for e in mb['eta']])
        mpt = mb.get('pT') or {}
        Fm = pt_f(mpt.get('min', spec[0]), mpt.get('max', spec[1]))
    comp = radial_flow.components(c.reshape(n_ev, K), s1.reshape(n_ev, K), s2.reshape(n_ev, K), W, F,
                                  [pt_f(lo, hi) for lo, hi in bins], Wm, Fm)
    return _radial_flow_data(comp, params, mb)


def _wrap_radial_flow(data, w):
    from analysis import radial_flow
    return radial_flow.core(data, w)


# ── Symmetric-cumulant SC(n,m) prepares ─────────────────────────────────────


def _sc_settings(params):
    """(m, n, eta window, pT window, normalization gap or None) of an SC record."""
    harms = [int(h) for h in (params.get('harmonics') or [])]
    if len(harms) == 3:
        if len(set(harms)) != 3 or min(harms) < 1:
            raise ValueError(f"symmetric cumulant SC(k, l, m): three distinct harmonics, got {harms}")
        if params.get('subevent_ranges') or params.get('normalization_eta_gap') is not None:
            raise ValueError("symmetric cumulant SC(k, l, m): one window (no subevents, no normalization gap)")
    elif len(harms) != 2:
        raise ValueError(f"symmetric cumulant of harmonics {harms}: SC(m, n) or SC(k, l, m)")
    sk = params.get('single_range', {})
    eta = tuple(sk.get('eta', (-0.8, 0.8)))
    pt = tuple(sk.get('pT', (0.2, 5.0)))
    if eta[0] is None or eta[1] is None:
        raise ValueError("symmetric cumulant needs kinematic_range.eta")
    gap = params.get('normalization_eta_gap')
    return harms[0], harms[1], eta, pt, gap


def _sc3_data(S, harms, normalized):
    """SC(k, l, m) (ALICE PRL 127 (2021) 092302, Eq. 5): the six-, four- and
    two-particle correlators of one window over distinct particles
    (flow_pt.distinct_gf, flow_pt.distinct), tuple-count event weights."""
    from analysis.flow_pt import distinct, distinct_gf
    k, l, m = harms
    W = 'full'
    out = {'N6': np.real(distinct_gf(S, [(W, h, 1) for h in (k, l, m, -k, -l, -m)])),
           'D6': np.real(distinct_gf(S, [(W, 0, 6)])),
           'D4': np.real(distinct(S, [(W, 0, 0)] * 4)), 'D2': np.real(distinct(S, [(W, 0, 0)] * 2))}
    for a, b in ((k, l), (k, m), (l, m)):
        out[f'N4_{a}{b}'] = np.real(distinct(S, [(W, a, 0), (W, b, 0), (W, -a, 0), (W, -b, 0)]))
    for a in (k, l, m):
        out[f'N2_{a}'] = np.real(distinct(S, [(W, a, 0), (W, -a, 0)]))
    out.update(three=tuple(harms), normalized=bool(normalized))
    return out


def _sc3_check(harms, n_harm):
    if sum(harms) >= n_harm:
        raise ValueError(f"SC{tuple(harms)} needs Q up to {sum(harms)} (its coincidence terms); the container "
                         f"stores harmonics below {n_harm}")


def _sc_subevents(params):
    """{A: (eta, pT), B: (eta, pT)} of a two-subevent SC record (particles AB), else None."""
    sr = params.get('subevent_ranges') or {}
    if not sr:
        return None
    if sorted(sr) != ['A', 'B']:
        raise ValueError("symmetric cumulant: two subevents A and B (particles: AB)")
    if params.get('normalization_eta_gap') is not None:
        raise ValueError("symmetric cumulant: subevents or normalization_eta_gap, not both")
    out = {}
    for lab, r in sr.items():
        eta, pt = tuple(r.get('eta') or (None, None)), tuple(r.get('pT') or (None, None))
        if None in eta or None in pt:
            raise ValueError(f"symmetric cumulant: subevent {lab} needs eta and pT")
        out[lab] = (eta, pt)
    return out


def _sc_sub_data(S, m, n, normalized):
    """Two-subevent SC(m, n) (the generic framework with an eta gap): <<m, n |
    -m, -n>> with m, n in one subevent and -m, -n in the other, <<m | -m>>,
    <<n | -n>> across them; both orientations pooled; distinct particles
    (analysis.flow_pt.distinct), tuple-count event weights."""
    from analysis.flow_pt import distinct
    out = {'N4': 0.0, 'D4': 0.0, 'N2m': 0.0, 'N2n': 0.0, 'D2': 0.0}
    for X, Y in (('A', 'B'), ('B', 'A')):
        out['N4'] = out['N4'] + distinct(S, [(X, m, 0), (X, n, 0), (Y, -m, 0), (Y, -n, 0)])
        out['D4'] = out['D4'] + np.real(distinct(S, [(X, 0, 0), (X, 0, 0), (Y, 0, 0), (Y, 0, 0)]))
        out['N2m'] = out['N2m'] + distinct(S, [(X, m, 0), (Y, -m, 0)])
        out['N2n'] = out['N2n'] + distinct(S, [(X, n, 0), (Y, -n, 0)])
        out['D2'] = out['D2'] + np.real(distinct(S, [(X, 0, 0), (Y, 0, 0)]))
    if S.missing:
        print(f"  note: harmonics {sorted(S.missing)} not stored; their coincidence terms dropped")
    out['normalized'] = bool(normalized)
    return out


def _sc_check_harmonics(m, n, n_harm):
    if m + n >= n_harm:
        raise ValueError(f"SC({m},{n}) needs Q_{m + n}; the container stores harmonics below {n_harm}")


def _sc_gap_windows(eta, gap):
    mid = 0.5 * (eta[0] + eta[1])
    return (eta[0], mid - gap / 2), (mid + gap / 2, eta[1])


def prepare_sc_2d(qv, params):
    """SC(m, n) on the 2D container: charged particles with the window's
    Jacobian weights; distinct-particle sums (analysis.correlators), so the
    weights' self-correlations are removed exactly.  With a normalization
    gap, <<2>>_m and <<2>>_n of the normalized SC come from the two halves
    of the window separated by the gap."""
    from analysis.correlators import Container2D, sc_arrays, two_particle_gap
    m, n, eta, pt, gap = _sc_settings(params)
    harms = [int(h) for h in params.get('harmonics')]
    if len(harms) == 3:
        from analysis.qvector import _overlap_fractions, _pt_squared
        from analysis.flow_pt import CellSums
        _sc3_check(harms, qv.Qn.shape[2])
        ix = list(charged_species_indices(getattr(qv, 'pdg_ids', None))[0])
        Qn = np.moveaxis(qv.Qn[:, ix], 2, -1)
        c = Qn[..., 0].real
        jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])[ix, :] / (2.0 * qv.rap_max)
        win = jac * np.asarray(_overlap_fractions(qv.pt_bin_edges, pt[0], pt[1], _pt_squared), dtype=float)[None, :]
        msk = win > 0
        return _sc3_data(CellSums(Qn[:, msk], c[:, msk], c[:, msk], c[:, msk], {'full': win[msk]}, qv.nsamples),
                         harms, params.get('normalized'))
    _sc_check_harmonics(m, n, qv.Qn.shape[2])
    idx, _cf = charged_species_indices(getattr(qv, 'pdg_ids', None))
    subs = _sc_subevents(params)
    if subs:
        from analysis.qvector import _overlap_fractions, _pt_squared
        from analysis.flow_pt import CellSums
        ix = list(idx)
        Qn = np.moveaxis(qv.Qn[:, ix], 2, -1)               # (ev, species, pT, h)
        c = Qn[..., 0].real
        wins = {}
        for lab, (e, p) in subs.items():
            jac = _make_jacobian_list(qv.pt_centers, qv.masses, e[0], e[1])[ix, :] / (2.0 * qv.rap_max)
            fpt = np.asarray(_overlap_fractions(qv.pt_bin_edges, p[0], p[1], _pt_squared), dtype=float)
            wins[lab] = jac * fpt[np.newaxis, :]
        return _sc_sub_data(CellSums(Qn, c, c, c, wins, qv.nsamples), m, n, params.get('normalized'))
    lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, pt[0], pt[1])

    def sample(window):
        return {'idx': list(idx), 'pt': (lo, hi), 'jac': _make_jacobian_list(qv.pt_centers, qv.masses, *window)}
    full = sample(eta)
    out = sc_arrays(Container2D(qv, full, full), m, n)
    if gap is not None:
        a, b = _sc_gap_windows(eta, gap)
        c = Container2D(qv, sample(a), sample(b))
        out['G2m'], out['GD'] = two_particle_gap(c, m)
        out['G2n'], _ = two_particle_gap(c, n)
    out['normalized'] = bool(params.get('normalized'))
    return out


def prepare_sc_3d(grid, params):
    """SC(m, n) on a unit-weight charged grid (see prepare_sc_2d)."""
    from analysis.correlators import Container3D, sc_arrays, two_particle_gap
    m, n, eta, pt, gap = _sc_settings(params)
    harms = [int(h) for h in params.get('harmonics')]
    if len(harms) == 3:
        from analysis.flow_pt import CellSums
        _sc3_check(harms, grid.Qn.shape[-1])
        win = np.asarray(grid.window_weights(eta[0], eta[1], pt[0], pt[1], fractional=True), dtype=float)
        msk = win > 0
        Qn = grid.Qn[:, msk]
        c = Qn[..., 0].real
        return _sc3_data(CellSums(Qn, c, c, c, {'full': win[msk]}, grid.nsamples), harms, params.get('normalized'))
    _sc_check_harmonics(m, n, grid.Qn.shape[-1])
    subs = _sc_subevents(params)
    if subs:
        from analysis.flow_pt import CellSums
        c = grid.Qn[..., 0].real
        wins = {lab: np.asarray(grid.window_weights(e[0], e[1], p[0], p[1], fractional=True), dtype=float)
                for lab, (e, p) in subs.items()}
        return _sc_sub_data(CellSums(grid.Qn, c, c, c, wins, grid.nsamples), m, n, params.get('normalized'))
    win = (eta[0], eta[1], pt[0], pt[1])
    out = sc_arrays(Container3D(grid, win, grid, win, True), m, n)
    if gap is not None:
        a, b = _sc_gap_windows(eta, gap)
        c = Container3D(grid, (a[0], a[1], pt[0], pt[1]), grid, (b[0], b[1], pt[0], pt[1]), False)
        out['G2m'], out['GD'] = two_particle_gap(c, m)
        out['G2n'], _ = two_particle_gap(c, n)
    out['normalized'] = bool(params.get('normalized'))
    return out


def _wrap_sc(data, w):
    """SC(m, n) = <<4>> - <<2>>_m <<2>>_n (event weights: the numbers of
    distinct 4-tuples and pairs); normalized: divided by <<2>>_m <<2>>_n,
    from the gapped subevents when the record gives a gap."""
    from analysis.correlators import _avg
    if 'three' in data:
        k, l, m = data['three']
        two = {a: _avg(data[f'N2_{a}'], data['D2'], w) for a in (k, l, m)}
        four = {(a, b): _avg(data[f'N4_{a}{b}'], data['D4'], w) for a, b in ((k, l), (k, m), (l, m))}
        six = _avg(data['N6'], data['D6'], w)
        sc = (six - four[k, l] * two[m] - four[k, m] * two[l] - four[l, m] * two[k]
              + 2.0 * two[k] * two[l] * two[m])
        return np.array([sc / (two[k] * two[l] * two[m]) if data.get('normalized') else sc])
    four = _avg(data['N4'], data['D4'], w)
    c2m, c2n = _avg(data['N2m'], data['D2'], w), _avg(data['N2n'], data['D2'], w)
    sc = four - c2m * c2n
    if not data.get('normalized'):
        return np.array([sc])
    if 'G2m' in data:
        c2m, c2n = _avg(data['G2m'], data['GD'], w), _avg(data['G2n'], data['GD'], w)
    return np.array([sc / (c2m * c2n)])


# ── Event-plane correlation NAC(n,m) (subevent) prepares ─────────────────────


def prepare_nac_2d(qv, params):
    """Weighted Q^1 vectors for subevents A and B in their eta/pT acceptances.

    Returns {'Q1_A': (n_events, n_harm) complex,
             'Q1_B': (n_events, n_harm) complex,
             'n': int, 'm': int}.
    Subevent boundaries come from params['subevent_ranges'] (set by
    extract_measurement_params from the record's subevents block).
    """
    sr = params.get('subevent_ranges', {})
    if len(sr) < 2:
        z = np.zeros((qv.n_events, 6), dtype=complex)
        return {'Q1_A': z, 'Q1_B': z, 'n': 0, 'm': 0}
    labels = sorted(sr.keys())
    eA = sr[labels[0]]['eta']; pTA = sr[labels[0]]['pT']
    eB = sr[labels[1]]['eta']; pTB = sr[labels[1]]['pT']
    jac_A = _make_jacobian_list(qv.pt_centers, qv.masses, eA[0], eA[1])
    jac_B = _make_jacobian_list(qv.pt_centers, qv.masses, eB[0], eB[1])
    Q1_A = _compute_weighted_qvectors(qv, jac_A, 1)
    Q1_B = _compute_weighted_qvectors(qv, jac_B, 1)
    harms = params.get('harmonics') or [0, 0]
    return {'Q1_A': Q1_A, 'Q1_B': Q1_B,
            'n': int(harms[0]), 'm': int(harms[1])}


def prepare_nac_3d(grid, params):
    """Q-vectors in two disjoint eta/pT acceptances from a QGridData."""
    sr = params.get('subevent_ranges', {})
    if len(sr) < 2:
        z = np.zeros((grid.n_events, 6), dtype=complex)
        return {'Q1_A': z, 'Q1_B': z, 'n': 0, 'm': 0}
    labels = sorted(sr.keys())
    eA = sr[labels[0]]['eta']; pTA = sr[labels[0]]['pT']
    eB = sr[labels[1]]['eta']; pTB = sr[labels[1]]['pT']
    Q1_A = grid.acceptance(eA[0], eA[1], pTA[0], pTA[1])
    Q1_B = grid.acceptance(eB[0], eB[1], pTB[0], pTB[1])
    harms = params.get('harmonics') or [0, 0]
    return {'Q1_A': Q1_A, 'Q1_B': Q1_B,
            'n': int(harms[0]), 'm': int(harms[1])}


def _wrap_nac(data, w):
    return compute_nac_mn(data['Q1_A'], data['Q1_B'], w, data['n'], data['m'])


def _window_inv_cosh(eta_min, eta_max):
    """Analytic Jac-weighted mean of 1/cosh(eta) over a window.

    dET/deta = < Sum mT / cosh(eta) >; 1/cosh(eta) is species- and
    pT-independent, so with the same dy/deta weighting used everywhere in 2D
    this window factor is exact up to narrow-window pT-direction mix.
    """
    from scipy import integrate
    num, _ = integrate.quad(lambda e: 1.0 / np.cosh(e),
                            eta_min, eta_max, limit=200)
    den = float(eta_max - eta_min)
    return num / den if den > 0 else 1.0




# ── scalar-product / event-plane differential v_n of a particle of interest ──
#
# POI: the record's species in the record's acceptance, narrowed by each
# differential bin.  Reference: charged hadrons in the reference windows --
# the comparison override `sp_ref_eta`, else the record's flow_reference
# (uniform, mirrored or segmented per bin), else the record's own window --
# with the reference block's pT, else the record's.  Self-correlations:
# |Q_ref|^2 loses Sum w_ref^2 (`dQ0_ref`), and Re<q_poi Q_ref*> loses the
# particles that are in both samples (`dQ_cross`).
#
# Until November 2026 the 2D prepare ignored the species and the
# flow_reference and subtracted Sum w instead of Sum w^2 from |Q_ref|^2;
# the 3D prepare took the reference from the species-selected grid (an
# identified-only reference) and, for a uniform declared reference that
# overlaps the POI (STAR's TPC halves), kept the POI's own particles in
# the numerator.

def _sp_bins(params):
    """(var, POI bins, record eta, record pT); a record without
    differential bins is one bin, its pT range."""
    sk = params.get('single_range', {})
    eta = tuple(sk.get('eta', (-1, 1)))
    pt = tuple(sk.get('pT', (0.1, 10)))
    var = params.get('differential_var') or 'pT'
    bins = [tuple(b) for b in (params.get('differential_bins') or [])]
    if not bins:
        var, bins = 'pT', [pt]
    return var, bins, eta, pt


def _sp_ref_windows(bins, var, eta, pt, params):
    """Per POI bin: (reference eta windows, reference pT), or None when the
    bin has no reference (left NaN, reported unavailable)."""
    override = params.get('sp_ref_eta')
    if override is not None:
        if (isinstance(override, (list, tuple)) and len(override) == 2
                and all(isinstance(x, (list, tuple)) for x in override)):
            wins = [(float(a), float(b)) for a, b in override]
        else:
            wins = [tuple(float(x) for x in override)]
        return [(wins, tuple(params.get('sp_ref_pt', pt)))] * len(bins)
    fr = params.get('flow_reference')
    if not fr:
        return [([eta], pt)] * len(bins)
    out = []
    for lo_b, hi_b in bins:
        p_lo, p_hi = (lo_b, hi_b) if var == 'eta' else eta
        ref = _ref_segment_for(fr, p_lo, p_hi)
        windows = [tuple(w) for w in (ref.get('eta') or [])]
        if ref.get('mirror') and windows:
            # "the subevent on the opposite side of midrapidity": the
            # declared window taken on the side opposite the POI bin; a bin
            # straddling eta = 0 gets both images.
            lo_w, hi_w = windows[0]
            if p_lo < 0 < p_hi:
                windows = [(-hi_w, -lo_w), (lo_w, hi_w)]
            elif p_hi > 0:
                windows = [(-hi_w, -lo_w)]
            else:
                windows = [(lo_w, hi_w)]
        out.append((windows, tuple(ref.get('pT') or pt)) if windows else None)
    return out


def _sp_poi_box(b, bins, var, eta, pt):
    lo_b, hi_b = bins[b]
    return ((lo_b, hi_b), pt) if var == 'eta' else (eta, (lo_b, hi_b))


def _sp_assemble(specs, ref_of, poi_of, shared_of, n_ev, H):
    """Arrays for _wrap_vn2_sp_diff from per-bin pieces.  ref_of(spec) ->
    (q, n, dq0); poi_of(b) -> (q, n); shared_of(b, spec) -> (n_ev,)."""
    nb = len(specs)
    q_poi = np.full((n_ev, H, nb), np.nan, complex)
    n_poi = np.full((n_ev, nb), np.nan)
    dq_cross = np.full((n_ev, nb), np.nan)
    uniform = all(sp == specs[0] for sp in specs) and specs[0] is not None
    cache = {}

    def ref(spec):
        key = (tuple(spec[0]), spec[1])
        if key not in cache:
            cache[key] = ref_of(spec)
        return cache[key]
    if uniform:
        q_ref, n_ref, dq0_ref = ref(specs[0])
    else:
        q_ref = np.full((n_ev, H, nb), np.nan, complex)
        n_ref = np.full((n_ev, nb), np.nan)
        dq0_ref = np.full((n_ev, nb), np.nan)
    for b, spec in enumerate(specs):
        q_poi[:, :, b], n_poi[:, b] = poi_of(b)
        if spec is None:
            continue
        if not uniform:
            q_ref[:, :, b], n_ref[:, b], dq0_ref[:, b] = ref(spec)
        dq_cross[:, b] = shared_of(b, spec)
    return {'q_poi': q_poi, 'n_poi': n_poi, 'q_ref': q_ref, 'n_ref': n_ref,
            'dQ0_ref': dq0_ref, 'dQ_cross': dq_cross}


def prepare_vn2_sp_diff_2d(qv, params):
    """2D: POI and reference from the species axis, Jacobian weights.

    On the boost-invariant container every particle lies in every eta
    window with the window's weight, so the POI-reference diagonal is
    Sum w_poi w_ref over the particles of both samples (common species,
    common pT cells), with the samples' charge factors."""
    from analysis.correlators import cell_sum, flow_vector_sum
    var, bins, eta, pt = _sp_bins(params)
    if eta[0] is None or eta[1] is None:
        nb, H = len(bins), qv.Qn.shape[2]
        return {'q_poi': np.full((qv.n_events, H, nb), np.nan, complex),
                'n_poi': np.full((qv.n_events, nb), np.nan),
                'q_ref': np.full((qv.n_events, H), np.nan, complex),
                'n_ref': np.full(qv.n_events, np.nan)}
    pid = _poi_species(params)
    pdg_ids = getattr(qv, 'pdg_ids', None)
    if is_charged(pid.get('species')):
        poi_idx, poi_cf = charged_species_indices(pdg_ids)
    else:
        poi_idx, poi_cf, found = _get_species_selection(pid, qv)
        if not found:
            raise ValueError(f"species {pid.get('species')!r} not in the container")
        if poi_idx is None:
            poi_idx = list(range(qv.Qn.shape[1]))
    ref_idx, ref_cf = charged_species_indices(pdg_ids)
    poi_idx, ref_idx = list(poi_idx), list(ref_idx)
    common = [i for i in poi_idx if i in ref_idx]
    ns = np.asarray(qv.nsamples, dtype=float)
    centers = qv.pt_centers

    def weights(windows):
        # (n_species, n_pt); a particle's weight is this over nsamples
        return sum(_make_jacobian_list(centers, qv.masses, lo, hi) for lo, hi in windows) / (2.0 * qv.rap_max)

    def cells(idx, w, sl):
        a = np.zeros((qv.Qn.shape[1], len(centers)))
        a[idx, sl] = w[idx, sl]
        return a

    def qsum(idx, w, sl, cf):
        return cf * flow_vector_sum(qv.Qn, cells(idx, w, sl)) / ns[:, None]

    def count(a):                                          # sum of the particles' weights a
        return cell_sum(qv.Qn[:, :, 0, :], a).real

    def poi_slice(lo, hi, differential):
        if differential:    # the sim cells whose centres fall in the bin
            return int(np.searchsorted(centers, lo)), int(np.searchsorted(centers, hi, side='right'))
        return _find_pt_slice_edges(qv.pt_bin_edges, lo, hi)

    boxes = []
    for b in range(len(bins)):
        (e_lo, e_hi), (p_lo, p_hi) = _sp_poi_box(b, bins, var, eta, pt)
        boxes.append((weights([(e_lo, e_hi)]), poi_slice(p_lo, p_hi, var == 'pT')))

    def poi_of(b):
        w, (lo, hi) = boxes[b]
        sl = slice(lo, hi)
        q = qsum(poi_idx, w, sl, poi_cf)
        return q, q[:, 0].real.copy()

    def ref_parts(spec):
        windows, rpt = spec
        w = weights(windows)
        lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, rpt[0], rpt[1])
        return w, lo, hi

    def ref_of(spec):
        w, lo, hi = ref_parts(spec)
        sl = slice(lo, hi)
        q = qsum(ref_idx, w, sl, ref_cf)
        return q, q[:, 0].real.copy(), ref_cf ** 2 * count(cells(ref_idx, w, sl) ** 2) / ns ** 2

    def shared_of(b, spec):
        wp, (plo, phi_) = boxes[b]
        wr, rlo, rhi = ref_parts(spec)
        lo, hi = max(plo, rlo), min(phi_, rhi)
        if not common or hi <= lo:
            return np.zeros(qv.n_events)
        sl = slice(lo, hi)
        return poi_cf * ref_cf * count(cells(common, wp * wr, sl)) / ns ** 2

    specs = _sp_ref_windows(bins, var, eta, pt, params)
    return _sp_assemble(specs, ref_of, poi_of, shared_of, qv.n_events, qv.Qn.shape[2])


def prepare_vn2_sp_diff_3d(container, params):
    """3D: receives the unselected container (selects_species); POI and
    reference are selected from it on unit weights.  The diagonal is the
    count of POI particles inside the reference (cells common to the POI
    box and a reference window), or zero for a POI outside the charged
    reference (Lambda, K0_S, ...)."""
    pid = _poi_species(params)
    poi = _unit_weights(container.select(pid))
    ref = _unit_weights(container.select({'species': 'charged'}))
    var, bins, eta, pt = _sp_bins(params)
    H, n_ev, nb = ref.Qn.shape[-1], ref.n_events, len(bins)
    if (getattr(poi, 'pt_integrated', False) or getattr(ref, 'pt_integrated', False)
            or eta[0] is None or eta[1] is None):
        return {'q_poi': np.full((n_ev, H, nb), np.nan, complex),
                'n_poi': np.full((n_ev, nb), np.nan),
                'q_ref': np.full((n_ev, H), np.nan, complex),
                'n_ref': np.full(n_ev, np.nan)}
    overlap = _poi_within_charged(container, pid)

    def poi_of(b):
        (e_lo, e_hi), (p_lo, p_hi) = _sp_poi_box(b, bins, var, eta, pt)
        q = poi.poi_acceptance(e_lo, e_hi, p_lo, p_hi)
        return q, q[:, 0].real

    def ref_of(spec):
        windows, rpt = spec
        q = sum(ref.acceptance(lo, hi, rpt[0], rpt[1]) for lo, hi in windows)
        return q, q[:, 0].real, q[:, 0].real

    def shared_of(b, spec):
        if not overlap:
            return np.zeros(n_ev)
        poi_eta, poi_pt = _sp_poi_box(b, bins, var, eta, pt)
        sh = _shared_count(poi, poi_eta, poi_pt, spec[0], spec[1])
        return np.zeros(n_ev) if sh is None else sh

    specs = _sp_ref_windows(bins, var, eta, pt, params)
    return _sp_assemble(specs, ref_of, poi_of, shared_of, n_ev, H)


def prepare_vn2_ep_diff_3d(grid, params):
    """Event-plane v2 per eta bin: q_poi and n_poi from the grid, no q_ref."""
    if getattr(grid, 'pt_integrated', False):
        H = grid.Qn.shape[-1]
        nb = max(len(params.get('differential_bins') or []), 1)
        nan = np.full((grid.n_events, H, nb), np.nan)
        return {'q_poi': nan, 'n_poi': np.full((grid.n_events, nb), np.nan)}
    sk = params.get('single_range', {})
    pt = sk.get('pT', (0.1, 10))
    bins = params.get('differential_bins') or []
    H = grid.Qn.shape[-1]
    nb = max(len(bins), 1)
    if not bins:
        return {'q_poi': np.full((grid.n_events, H, nb), np.nan),
                'n_poi': np.full((grid.n_events, nb), np.nan)}
    q_poi = np.full((grid.n_events, H, len(bins)), np.nan, complex)
    n_poi = np.full((grid.n_events, len(bins)), np.nan)
    for b, (lo_b, hi_b) in enumerate(bins):
        qq = grid.acceptance(lo_b, hi_b, pt[0], pt[1])
        q_poi[:, :, b] = qq
        n_poi[:, b] = qq[:, 0].real
    return {'q_poi': q_poi, 'n_poi': n_poi}


def _wrap_vn2_ep_diff_eta(data, w):
    return compute_vn2_ep_diff_eta(data['q_poi'], data['n_poi'], w)


def prepare_vn2_ep_diff_pT_3d(grid, params):
    """Event-plane v2 per pT bin: q_poi/n_poi per pT bin in the eta window."""
    if getattr(grid, 'pt_integrated', False):
        H = grid.Qn.shape[-1]
        nb = max(len(params.get('differential_bins') or []), 1)
        nan = np.full((grid.n_events, H, nb), np.nan)
        return {'q_poi': nan, 'n_poi': np.full((grid.n_events, nb), np.nan)}
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    bins = params.get('differential_bins') or []
    H = grid.Qn.shape[-1]
    nb = max(len(bins), 1)
    if not bins or eta[0] is None:
        return {'q_poi': np.full((grid.n_events, H, nb), np.nan),
                'n_poi': np.full((grid.n_events, nb), np.nan)}
    q_poi = np.full((grid.n_events, H, len(bins)), np.nan, complex)
    n_poi = np.full((grid.n_events, len(bins)), np.nan)
    for b, (lo_b, hi_b) in enumerate(bins):
        qq = grid.acceptance(eta[0], eta[1], lo_b, hi_b)
        q_poi[:, :, b] = qq
        n_poi[:, b] = qq[:, 0].real
    return {'q_poi': q_poi, 'n_poi': n_poi}


def _wrap_vn2_ep_diff_pT(data, w):
    return compute_vn2_ep_diff_pT(data['q_poi'], data['n_poi'], w)


def prepare_vn3_single_3d_ep(grid, params):
    """Event-plane v3 integrated: just Qn from the grid."""
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    if eta[0] is None or eta[1] is None:
        return {'Qn': np.zeros((grid.n_events, 6), dtype=complex)}
    pt = sk.get('pT', (0.1, 10))
    return {'Qn': grid.acceptance(eta[0], eta[1], pt[0], pt[1])}


def _wrap_vn3_ep(data, w):
    return compute_vn3_ep(data['Qn'], w)


def prepare_vn2_single_3d_ep(grid, params):
    """Event-plane v2 integrated: just Qn from the grid."""
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    if eta[0] is None or eta[1] is None:
        return {'Qn': np.zeros((grid.n_events, 6), dtype=complex)}
    pt = sk.get('pT', (0.1, 10))
    return {'Qn': grid.acceptance(eta[0], eta[1], pt[0], pt[1])}


def _wrap_vn2_ep(data, w):
    return compute_vn2_ep(data['Qn'], w)


def _odd_windows(windows):
    """eta-odd weighting of reference windows: (lo, hi, +1 or -1); a window
    across eta = 0 splits there."""
    out = []
    for lo, hi in windows:
        if lo >= 0:
            out.append((lo, hi, 1.0))
        elif hi <= 0:
            out.append((lo, hi, -1.0))
        else:
            out += [(lo, 0.0, -1.0), (0.0, hi, 1.0)]
    return out


def _odd_q(grid, wins, pt):
    """Harmonic-1 Q-vector of signed windows and its self-correlation (count)."""
    q = np.zeros(grid.n_events, complex)
    n = np.zeros(grid.n_events)
    for lo, hi, sg in wins:
        a = grid.acceptance(lo, hi, pt[0], pt[1])
        q += sg * a[:, 1]
        n += a[:, 0].real
    return q, n


def _odd_shared(grid, wins_a, wins_b, pt_a, pt_b):
    """Diagonal of Re<Q_a Q_b*> for signed windows: the particles in both,
    each weighted by the product of its two signs."""
    tot = np.zeros(grid.n_events)
    lo_pt, hi_pt = max(pt_a[0], pt_b[0]), min(pt_a[1], pt_b[1])
    if hi_pt <= lo_pt:
        return tot
    for la, ha, sa in wins_a:
        for lb, hb, sb in wins_b:
            lo, hi = max(la, lb), min(ha, hb)
            if hi > lo:
                tot += sa * sb * grid.acceptance(lo, hi, lo_pt, hi_pt)[:, 0].real
    return tot


def _momentum_fractions(grid, p_range, mass, n_sub=8):
    """Fraction of each (axis, pT) cell with p_min <= |p| < p_max: n_sub x
    n_sub points per cell, uniform in the axis variable and in pT**2 (the
    density the fractional window weights assume).  Eta cells: |p| = pT
    cosh(eta); rapidity cells of mass m: |p|**2 = pT**2 + mT**2 sinh(y)**2."""
    ax, pe = np.asarray(grid.axis_edges, float), np.asarray(grid.pt_edges, float)
    u = (np.arange(n_sub) + 0.5) / n_sub
    a = ax[:-1, None] + np.diff(ax)[:, None] * u                          # (n_ax, n_sub)
    pt = np.sqrt(pe[:-1, None] ** 2 + np.diff(pe ** 2)[:, None] * u)      # (n_pt, n_sub)
    A, P = a[:, None, :, None], pt[None, :, None, :]
    if getattr(grid, 'rapidity_binned', False):
        mt2 = P ** 2 + float(grid.y_mass) ** 2
        p = np.sqrt(P ** 2 + mt2 * np.sinh(A) ** 2)
    else:
        p = P * np.cosh(A)
    inside = (p >= p_range[0]) & (p < p_range[1])
    return inside.mean(axis=(2, 3))


def _poi_cell_weights(grid, var, lo, hi, pt, p_range, eta=None):
    """Cell weights of a POI window, fractional: an eta window by overlap
    (uniform in eta and pT**2), a rapidity window mapped per pT cell with the
    species' mass; times the momentum-cut fractions.  A rapidity window may
    also carry an eta window (tracks in STAR's TPC, |eta| < 1): times its
    cell fractions.  POI sums enter the correlations linearly, so a cut
    cell counts with its share; the self-pairs with the reference follow
    (_odd_shared_cells).  (Until November 2026 an eta window took whole
    cells by its snapped edges: a bin narrower than a cell, STAR's EPD rings
    on 0.1-0.2 cells, came out empty or doubled.)"""
    if var == 'y':
        W = grid.window_weights(lo, hi, pt[0], pt[1], var='y', mass=grid.mass, fractional=True)
        if eta is not None and eta[0] is not None and eta[1] is not None:
            W = W * grid.window_weights(eta[0], eta[1], 0.0, 1e9, fractional=True)
    else:
        W = grid.window_weights(lo, hi, pt[0], pt[1], fractional=True)
    if p_range is not None:
        W = W * _momentum_fractions(grid, p_range, getattr(grid, 'mass', None))
    return W


def _odd_shared_cells(grid, W, wins, rpt):
    """POI particles (cell weights W) inside the signed reference windows:
    the diagonal of Re<q_poi Q_ref*> when the POI is a reference particle."""
    tot = np.zeros(grid.n_events)
    frac = bool(getattr(grid, 'rapidity_binned', False))
    for lo, hi, sg in wins:
        Wr = grid.window_weights(lo, hi, rpt[0], rpt[1], fractional=frac)
        if (W * Wr).any():
            tot += sg * grid._weighted(W * Wr)[:, 0].real
    return tot


def prepare_v1_odd_3d(container, params):
    """Rapidity-odd v1(eta) or v1(y): per POI bin its eta-odd reference (from
    flow_reference, by |eta| segment), plus the reference of the
    sign-convention window, which every bin is aligned to.

    Receives the unselected container (selects_species): the POI is the
    record's species, the reference charged hadrons, the sign window
    flow_reference.sign_convention's species (default the record's).  y
    bins (an identified species) map per pT cell with the species' mass
    (fractional cells); a total-momentum cut (kinematic_range.p) weights
    each POI cell by its fraction inside it, and an eta window of a y-binned
    record (kinematic_range.eta) likewise.  (Until November 2026 charged
    hadrons in eta bins only, every sum from the record's species grid.)"""
    fr = params.get('flow_reference') or {}
    bins = params.get('differential_bins') or []
    var = 'y' if params.get('differential_var') == 'y' else 'eta'
    pt = (params.get('single_range') or {}).get('pT', (0.1, 10))
    p_range = params.get('momentum_range')
    pid = _poi_species(params)
    poi = _unit_weights(container.select(pid))
    ref = _unit_weights(container.select({'species': 'charged'}))
    sw_pid = {'species': fr.get('sign_species')} if fr.get('sign_species') else pid
    sw_grid = poi if sw_pid == pid else _unit_weights(container.select(sw_pid))
    n_ev, nb = ref.n_events, max(len(bins), 1)
    sw_var = fr.get('sign_var') or 'eta'
    if (any(getattr(g, 'pt_integrated', False) for g in (poi, ref, sw_grid)) or not bins
            or not fr.get('sign_convention') or (var == 'y' and getattr(poi, 'mass', None) is None)
            or (sw_var == 'y' and getattr(sw_grid, 'mass', None) is None)
            or species_unavailable(sw_pid, container)):
        nan = np.full((n_ev, nb), np.nan)
        return {'q_poi': nan.astype(complex), 'n_poi': nan, 'q_ref': nan.astype(complex), 'n_ref': nan,
                'dq': nan, 'align_shared': nan, 'q_c': np.full(n_ev, np.nan, complex),
                'n_c': np.full(n_ev, np.nan), 'q_sw': np.full(n_ev, np.nan, complex),
                'n_sw': np.full(n_ev, np.nan), 'dq_sw': np.full(n_ev, np.nan), 'sign': 1.0}

    def ref_for(lo, hi):
        seg = _ref_segment_for(fr, lo, hi)
        return _odd_windows(seg['eta']), (seg.get('pT') or pt)

    (sw_lo, sw_hi), sign = fr['sign_convention']
    sw_pt = fr.get('sign_pT') or pt
    wins_c, pt_c = ref_for(sw_lo, sw_hi)
    q_c, n_c = _odd_q(ref, wins_c, pt_c)
    W_sw = _poi_cell_weights(sw_grid, sw_var, sw_lo, sw_hi, sw_pt, None)
    a_sw = sw_grid._weighted(W_sw)
    poi_in_ref = _poi_within_charged(container, pid)
    out = {k: np.zeros((n_ev, nb), complex if k in ('q_poi', 'q_ref') else float)
           for k in ('q_poi', 'n_poi', 'q_ref', 'n_ref', 'dq', 'align_shared')}
    for b, (lo, hi) in enumerate(bins):
        W = _poi_cell_weights(poi, var, lo, hi, pt, p_range, (params.get('single_range') or {}).get('eta'))
        a = poi._weighted(W)
        wins, rpt = ref_for(lo, hi)
        q_r, n_r = _odd_q(ref, wins, rpt)
        out['q_poi'][:, b], out['n_poi'][:, b] = a[:, 1], a[:, 0].real
        out['q_ref'][:, b], out['n_ref'][:, b] = q_r, n_r
        if poi_in_ref:
            out['dq'][:, b] = _odd_shared_cells(poi, W, wins, rpt)
        out['align_shared'][:, b] = _odd_shared(ref, wins, wins_c, rpt, pt_c)
    dq_sw = (_odd_shared_cells(sw_grid, W_sw, wins_c, pt_c) if _poi_within_charged(container, sw_pid)
             else np.zeros(n_ev))
    out.update(q_c=q_c, n_c=n_c, q_sw=a_sw[:, 1], n_sw=a_sw[:, 0].real, dq_sw=dq_sw, sign=float(sign))
    return out


def _wrap_v1_odd(data, w):
    return compute_v1_odd_sp_diff_eta(data, w)


# ── rapidity-even v1: factorization of the v11 pair matrix (analysis.v1_even) ──

def _v1_even_layout(params):
    """The pT bins of the pair matrix and the roles of their indices:
    {'bins': [(lo, hi)], 'grid', 'targets': index tuples, 'sign_bin', 'sign',
    'absolute'}.  Targets: the record's bins (or its pT window); grid:
    v1_even.fit_pT_bins (default the targets); sign: the sign_convention
    window."""
    ve = params.get('v1_even') or {}
    pt = tuple((params.get('single_range') or {}).get('pT', (0.2, 3.0)))
    targets = [tuple(map(float, b)) for b in (params.get('differential_bins') or [pt])]
    grid = [tuple(map(float, b)) for b in (ve.get('fit_pT_bins') or targets)]
    sc = ve.get('sign_convention') or {}
    sign_win = (float(sc['pT']['min']), float(sc['pT']['max'])) if sc.get('pT') else None
    bins = []

    def index(b):
        if b not in bins:
            bins.append(b)
        return bins.index(b)
    g = tuple(index(b) for b in grid)
    t = tuple(index(b) for b in targets)
    s = index(sign_win) if (sign_win and not ve.get('absolute')) else None
    return {'bins': bins, 'grid': g, 'targets': t, 'sign_bin': s,
            'sign': -1.0 if sc.get('sign') == 'negative' else 1.0, 'absolute': bool(ve.get('absolute'))}


def prepare_v1_even_2d(qv, params):
    """Distinct-pair sums N[e, k, l] = sum cos(phi_i - phi_j), D = sum of pair
    weights, i in pT bin k, j in bin l, on the boost-invariant container:
    the pairs of a particle with itself (bins sharing cells) removed with
    the Jacobian weights.  The eta gap only removes such pairs here, since
    the correlation is flat in rapidity."""
    from analysis.correlators import Container2D
    from analysis.v1_even import drop_rounding
    lay = _v1_even_layout(params)
    pid = _poi_species(params)
    if is_charged(pid.get('species')):
        idx, _ = charged_species_indices(getattr(qv, 'pdg_ids', None))
    else:
        idx, _, found = _get_species_selection(pid, qv)
        if not found:
            raise ValueError(f"species {pid.get('species')!r} not in the container")
        idx = list(range(qv.Qn.shape[1])) if idx is None else idx
    if qv.Qn.shape[2] < 2:
        raise ValueError('rapidity-even v1 needs Q_1 in the container')
    eta = tuple((params.get('single_range') or {}).get('eta', (-1, 1)))
    jac = _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])
    centers = qv.pt_centers
    sets = [{'idx': list(idx), 'jac': jac,
             'pt': (int(np.searchsorted(centers, lo)), int(np.searchsorted(centers, hi, side='right')))}
            for lo, hi in lay['bins']]
    K, n_ev = len(sets), qv.Qn.shape[0]
    q = [Container2D(qv, s, s)(1, 1, 0) for s in sets]
    m = [Container2D(qv, s, s)(0, 1, 0).real for s in sets]
    N, D = np.zeros((n_ev, K, K)), np.zeros((n_ev, K, K))
    for k in range(K):
        for l in range(k, K):
            shared = Container2D(qv, sets[k], sets[l])(0, 1, 1).real
            n_kl, d_kl = drop_rounding(np.real(q[k] * np.conj(q[l])) - shared, m[k] * m[l] - shared, m[k] * m[l])
            N[:, k, l] = N[:, l, k] = n_kl
            D[:, k, l] = D[:, l, k] = d_kl
    return {'N': N, 'D': D, 'layout': lay}


def prepare_v1_even_3d(container, params):
    """Pair sums as prepare_v1_even_2d on unit-weight eta cells, the pairs
    of cells i, j weighted by the fraction of their particle pairs beyond
    eta_gap (QGridData.pair_gap_fractions); pairs of a particle with itself
    removed.  Receives the unselected container (selects_species)."""
    from analysis.v1_even import drop_rounding
    lay = _v1_even_layout(params)
    grid = _unit_weights(container.select(_poi_species(params)))
    if getattr(grid, 'rapidity_binned', False) or getattr(grid, 'pt_integrated', False):
        raise ValueError('rapidity-even v1 needs a pT-binned eta grid')
    if grid.Qn.shape[-1] < 2:
        raise ValueError('rapidity-even v1 needs Q_1 in the container')
    eta = tuple((params.get('single_range') or {}).get('eta', (-1, 1)))
    gap = float(params.get('eta_gap') or 0.0)
    n_ax = len(grid.axis_edges) - 1
    G = grid.pair_gap_fractions(gap) if gap > 0 else np.ones((n_ax, n_ax))
    gd = np.diag(G)
    Q = grid.Qn
    W = [grid.window_weights(eta[0], eta[1], lo, hi) for lo, hi in lay['bins']]
    rs = [_row_sums(grid, w)[..., :2] for w in W]          # per eta cell: counts, Q_1
    q = [r[..., 1] for r in rs]
    m = [r[..., 0].real for r in rs]
    Gq = [np.conj(x) @ G.T for x in q]                    # sum_j G_ij q*_j
    Gm = [x @ G.T for x in m]
    K, n_ev = len(W), Q.shape[0]
    N, D = np.zeros((n_ev, K, K)), np.zeros((n_ev, K, K))
    for k in range(K):
        for l in range(k, K):
            n_kl = np.real(np.einsum('ei,ei->e', q[k], Gq[l]))
            d_kl = np.einsum('ei,ei->e', m[k], Gm[l])
            # a particle in both bins is not its own pair (same cell: weight G_ii)
            shared = _row_sums(grid, W[k] * W[l])[..., 0].real @ gd
            n_kl, d_kl = drop_rounding(n_kl - shared, d_kl - shared, d_kl)
            N[:, k, l] = N[:, l, k] = n_kl
            D[:, k, l] = D[:, l, k] = d_kl
    return {'N': N, 'D': D, 'layout': lay}


def _core_v1_even(data, w):
    from analysis.v1_even import class_matrix, class_pairs, v1_from_matrix
    lay = data['layout']
    V = class_matrix(data['N'], data['D'], w)
    return v1_from_matrix(V, list(lay['grid']), list(lay['targets']), lay['sign_bin'],
                          lay['sign'], lay['absolute'], weights=class_pairs(data['D'], w))


def _abs_eta_range(lo_b, hi_b):
    """Map a signed POI bin to its |eta| interval."""
    if lo_b >= 0:
        return lo_b, hi_b
    if hi_b <= 0:
        return -hi_b, -lo_b
    return 0.0, max(-lo_b, hi_b)      # bin straddles midrapidity


def _ref_segment_for(fr, lo_b, hi_b):
    """Pick the flow_reference definition governing the POI bin (lo_b, hi_b).

    Segment applicability is expressed in |eta| (``applies_to_eta``), so the
    bin is first mapped to its |eta| interval -- comparing signed eta
    against an |eta| range would leave every negative bin matching nothing
    and silently fall through to an empty reference (NaN).

    A differential bin may also straddle the boundary between two reference
    segments (PHOBOS Fig. 5 switches from the track-based to the mirrored
    hit-based reference at |eta| ~ 1.8, and its bins are ~0.1-0.9 wide), so
    containment is too strict: choose the segment with the largest |eta|
    OVERLAP with the bin.  Falls back to the top-level definition when no
    segment overlaps at all.
    """
    if not fr:
        return None
    segs = fr.get('segments') or []
    a_lo, a_hi = _abs_eta_range(lo_b, hi_b)
    best, best_ov = None, 0.0
    for s in segs:
        s_lo, s_hi = s['applies_to_eta']
        ov = min(a_hi, s_hi) - max(a_lo, s_lo)
        if ov > best_ov:
            best, best_ov = s, ov
    return best or fr


def _shared_count(grid, poi_eta, poi_pt, ref_windows, ref_pt):
    """Particles common to the POI box and the reference window(s).

    This is the diagonal of Re<Q_poi Q_ref*>: every particle counted here
    appears once as POI and once as reference, contributing exactly 1 to
    the double sum, so it -- and only it -- is self-correlation.

    It is purely geometric and needs no overlap TEST:
      * disjoint windows      -> empty intersection -> 0
      * POI nested in ref     -> the whole POI -> N_poi
      * partially overlapping  -> the shared piece
      * mirrored reference on the opposite side of midrapidity -> 0
        automatically, because the two eta ranges do not meet.
    """
    lo_pt = max(poi_pt[0], ref_pt[0])
    hi_pt = min(poi_pt[1], ref_pt[1])
    if hi_pt <= lo_pt:
        return None
    acc = None
    for (wlo, whi) in ref_windows or []:
        if min(poi_eta[1], whi) <= max(poi_eta[0], wlo):
            continue
        c = grid.shared((poi_eta[0], poi_eta[1], poi_pt[0], poi_pt[1]),
                        (wlo, whi, ref_pt[0], ref_pt[1]))[:, 0].real
        acc = c if acc is None else acc + c
    return acc


def _wrap_vn2_sp_diff(data, w):
    # dQ0_ref (Sum w^2; = n_ref on unit weights) removes the reference's own
    # auto-correlation from |Q_ref|^2; dQ_cross removes the POI/reference
    # diagonal from the numerator.
    return _core_vn2_sp_diff(data['q_poi'], data['n_poi'],
                             data['q_ref'], w,
                             dQ_cross=data.get('dQ_cross'),
                             n_ref=data.get('dQ0_ref', data.get('n_ref')))


def _wrap_vn2_sp_diff_means(data, w):
    return _core_vn2_sp_diff_means(data['q_poi'], data['n_poi'],
                                   data['q_ref'], data['n_ref'], w,
                                   dQ_cross=data.get('dQ_cross'),
                                   dQ0_ref=data.get('dQ0_ref'))

def _q_window_2d(qv, eta_lo, eta_hi, pt_lo, pt_hi, species_idx,
                 charge_factor):
    """Q-vectors, counts, and Σw² in an (eta, pT) window (2D container)."""
    Qn, jac = cut_qvectors(qv, eta_lo, eta_hi)
    if species_idx is not None:
        Qn = Qn[:, species_idx, :, :]
    lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, pt_lo, pt_hi)
    q = Qn[:, :, :, lo:hi].sum(axis=(1, 3)) * charge_factor
    n = Qn[:, :, 0, lo:hi].sum(axis=(1, 2)).real * charge_factor
    w = (jac[np.newaxis, :, :]
         / (2.0 * qv.rap_max * qv.nsamples[:, np.newaxis, np.newaxis]))
    if species_idx is not None:
        w = w[:, species_idx, :]
    dq0 = (qv.Qn[:, :, 0, :].real[:, species_idx, :]
           if species_idx is not None else qv.Qn[:, :, 0, :].real)
    dq0 = (dq0[:, :, lo:hi] * w[:, :, lo:hi] ** 2).sum(axis=(1, 2))
    dq0 *= charge_factor ** 2
    return q, n, dq0


def _sp_integrated(prepare_diff):
    """Integrated v_n{SP} prepare from the differential one with a single
    bin, the record's pT window (_sp_bins): the POI is the record species
    in the record acceptance, the reference charged hadrons in the
    flow_reference windows with the reference pT (default: the record
    window), the diagonal the particles in both.  compute_vn2_sp keeps its
    normalization, <Q_poi Q_ref*> / (<M_poi> sqrt(<|Q_ref|^2> - Sum w^2)).
    (Until November 2026 the 3D prepare took the record's eta window at all
    pT, ignoring the pT window, species and flow_reference, and the 2D
    reference took the record's pT.)"""
    def prepare(container, params):
        d = prepare_diff(container, params)
        out = {'q_poi': d['q_poi'][:, :, 0], 'n_poi': d['n_poi'][:, 0],
               'q_ref': d['q_ref'], 'n_ref': d['n_ref'], 'same_window': False}
        if d.get('dQ0_ref') is not None:
            out['dQ0_ref'] = d['dQ0_ref']
        if d.get('dQ_cross') is not None:
            out['dQ_cross'] = d['dQ_cross'][:, 0]
        return out
    prepare.__name__ = prepare_diff.__name__.replace('_diff', '')
    prepare.__doc__ = _sp_integrated.__doc__
    return prepare


def _wrap_vn2_sp(data, w):
    # Same-window prepares set q_ref = q_poi; the diagonal is N_poi and
    # same_window subtracts it.  Separate-reference prepares (EPD/ZDC)
    # set same_window=False.
    return compute_vn2_sp(
        data['q_poi'], data['q_ref'], data['n_poi'], data['n_ref'], w,
        same_window=bool(data.get('same_window', True)),
        dQ_cross=data.get('dQ_cross'),
        dQ0_poi=data.get('dQ0_poi'), dQ0_ref=data.get('dQ0_ref'))


# ── v_n{6}, v_n{8}: exact distinct-particle sums (analysis.correlators) ───────
#
# <2k> over distinct particles of one sample from the single-particle sums
# S(h, 0, p) = sum w^p e^{ih phi}: 2D containers with their window weights
# (Jacobians), 3D grids with unit weights.  Harmonics beyond the stored
# ones enter only self-correlation terms of coinciding particles (relative
# order 1/M_eff): they are dropped with a note, as for v_n{4}.  (Until
# November 2026 the 2D cores required an integer multiplicity, which the
# weighted M = sum w never is: <6> and <8> were set to 0, so c{6} was
# 3 v^6 instead of 4 v^6 without fluctuations and of either sign with them;
# the 3D prepares refused, or before that returned None.)

def _ref_sample_2d(qv, params):
    pdg_ids = getattr(qv, 'pdg_ids', None)
    pid = _poi_species(params)
    if is_charged(pid.get('species')):
        idx, _ = charged_species_indices(pdg_ids)
    else:
        idx, _, found = _get_species_selection(pid, qv)
        if not found:
            raise ValueError(f"species {pid.get('species')!r} not in the container")
        if idx is None:
            idx = list(range(qv.Qn.shape[1]))
    (eta, pt), _bins, _diff = _cumulant_windows(params)
    lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, pt[0], pt[1])
    return {'idx': list(idx), 'pt': (lo, hi), 'jac': _make_jacobian_list(qv.pt_centers, qv.masses, eta[0], eta[1])}


def _note_missing_multi(S, order, n_harm, h):
    from analysis.correlators import _NOTED
    missing = [j for j in range(2, order // 2 + 1) if j * h >= n_harm]
    key = ('multi', order, n_harm, h)
    if missing and key not in _NOTED:
        _NOTED.add(key)
        w1, w2 = np.real(S(0, 0, 1)), np.real(S(0, 0, 2))
        ok = w2 > 0
        m_eff = float(np.median(w1[ok] ** 2 / w2[ok])) if ok.any() else float('nan')
        print(f"  note: v_{h}{{{order}}}: Q_{{{', '.join(str(j * h) for j in missing)}}} not stored (harmonics < "
              f"{n_harm}); the self-correlation terms of {', '.join(map(str, missing))} coinciding particles "
              f"(relative order 1/M_eff, median M_eff = {m_eff:.3g}) are dropped")


def _prepare_multi(order, dim):
    def prepare(container, params):
        from analysis.correlators import Container2D, Container3D, reference_cumulant_arrays
        h = int(params.get('harmonic', 2))
        if dim == '2d':
            ref = _ref_sample_2d(container, params)
            S = Container2D(container, ref, ref)
            n_harm = container.Qn.shape[2]
        else:
            (eta, pt), _bins, _diff = _cumulant_windows(params)
            win = (eta[0], eta[1], pt[0], pt[1])
            S = Container3D(container, win, container, win, True)
            n_harm = container.Qn.shape[-1]
        if h >= n_harm:
            raise ValueError(f"v_{h}{{{order}}}: harmonic {h} is not stored")
        _note_missing_multi(S, order, n_harm, h)
        return reference_cumulant_arrays(S, n_harm, order)
    prepare.__name__ = f'prepare_vn{order}_single_{dim}'
    return prepare


def _core_multi(order):
    def core(data, w):
        from analysis.correlators import reference_cumulants, vn_from_cumulant
        return vn_from_cumulant(reference_cumulants(data, w, order)[order], order)
    return core


prepare_vn6_single_2d = _prepare_multi(6, '2d')
prepare_vn6_single_3d = _prepare_multi(6, '3d')
prepare_vn8_single_2d = _prepare_multi(8, '2d')
prepare_vn8_single_3d = _prepare_multi(8, '3d')
_core_vn6_exact = _core_multi(6)
_core_vn8_exact = _core_multi(8)


def prepare_dET_2d(qv, params):
    """dET/deta from a flat-y container.

    E_T = mT / cosh(eta) splits into an exactly-storable eta-independent
    piece (Sum mT per species/pT bin; bin-midpoint fallback mT(mid, mass))
    times the analytic window factor <1/cosh(eta)>.
    """
    z = np.zeros(qv.n_events)
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    if eta[0] is None or eta[1] is None:
        return {'sum_et': z, 'delta_eta': 1.0}
    species_idx, cf, found = _get_species_selection(params.get('particle_id'), qv)
    if not found:
        return {'sum_et': z, 'delta_eta': 1.0}
    lo, hi = _find_pt_slice_edges(qv.pt_bin_edges, *sk.get('pT', (0.1, 10)))
    counts_raw = qv.Qn[:, :, 0, :].real
    if getattr(qv, 'sum_mT', None) is not None:
        mt_src = qv.sum_mT
    else:
        # counts-carrying numerator: Sum_b N_b * mT(mid_b, mass_species)
        masses = np.asarray(qv.masses, dtype=float)[:, np.newaxis]
        mids = 0.5 * (qv.pt_bin_edges[:-1] + qv.pt_bin_edges[1:])
        mt_cell = np.sqrt(masses ** 2 + mids[np.newaxis, :] ** 2)
        mt_src = counts_raw * np.broadcast_to(mt_cell, counts_raw.shape)
    c = counts_raw[:, species_idx, :] if species_idx is not None else counts_raw
    mt = mt_src[:, species_idx, :] if species_idx is not None else mt_src
    Qn_cut, jac = cut_qvectors(qv, eta[0], eta[1])
    jac_s = jac[species_idx, :] if species_idx is not None else jac
    from analysis.observables_2d import _compute_weighted_moment
    sum_mt = _compute_weighted_moment(qv, jac_s, mt, lo, hi)
    # Charge factor as for yields: sims store positive charges only.
    R = _window_inv_cosh(eta[0], eta[1])
    return {'sum_et': sum_mt * R * (cf or 1.0),
            'delta_eta': abs(eta[1] - eta[0])}


def prepare_dET_3d(grid, params):
    """Exact dET/deta from the sum_ET slot; midpoint-mT fallback otherwise."""
    z = np.zeros(grid.n_events)
    sk = params.get('single_range', {})
    eta = sk.get('eta', (-1, 1))
    if eta[0] is None or eta[1] is None:
        return {'sum_et': z, 'delta_eta': 1.0}
    pt = sk.get('pT', (0.1, 10))
    # NOTE: the incoming grid is already charge-factored by the upstream
    # grid.select() call (sum_ET carries the xCF); do NOT re-apply cf here,
    # otherwise charged dET/deta is double-counted (factor-of-2 bug).
    if getattr(grid, 'sum_ET', None) is not None:
        # exact stored E_T column
        sum_et = _window_sum(grid, grid.sum_ET, eta, pt, fractional=True) / grid.nsamples
    elif getattr(grid, 'rapidity_binned', False):
        raise ValueError("dET/deta on a rapidity-binned grid needs its sum_ET")
    else:
        se, sp_ = _grid_slices(grid, eta, pt)
        # no per-cell species on grids: charged-pion mass approximation
        m_pi = 0.13957
        mids = 0.5 * (grid.pt_edges[:-1] + grid.pt_edges[1:])
        ch = 0.5 * (grid.eta_edges[:-1] + grid.eta_edges[1:])
        ET_grid = np.sqrt((mids ** 2)[np.newaxis, np.newaxis, :]
                          + ((m_pi * np.cosh(ch)) ** 2)[np.newaxis, :,
                                                        np.newaxis])
        counts = grid.Qn[:, :, :, 0].real
        sum_et = (counts[:, se, sp_] * ET_grid[:, se, sp_]).sum(axis=(1, 2), dtype=np.float64) \
            / grid.nsamples
    return {'sum_et': sum_et,
            'delta_eta': abs(eta[1] - eta[0])}


def _wrap_dET(data, w):
    return compute_dET_deta(data['sum_et'], data['delta_eta'], w)


# ── PIPELINE_DISPATCH table ───────────────────────────────────────────

PIPELINE_DISPATCH = {
    "vn2_single": {
        "core_fn": _poi_core(2, 'integrated'),
        "prepare_data_2d": _poi_prepares(2)[0],
        "prepare_data_3d": _poi_prepares(2)[1],
        "selects_species": True,
        "n_obs_per_cent": 5,
        "description": "v_n{2} single-acceptance integrated (POI vs charged reference)",
    },
    "vn2_single_mor": {
        "core_fn": _wrap_vn2_single_mor,
        "prepare_data_2d": prepare_vn2_single_2d,
        "prepare_data_3d": prepare_vn2_single_3d,
        "n_obs_per_cent": 5,
        "description": "v_n{2} single-acceptance, mean-of-ratios (JETSCAPE verbatim)",
    },
    "vn2_gap": {
        "core_fn": _wrap_vn2_gap,
        "prepare_data_2d": prepare_vn2_gap_2d,
        "prepare_data_3d": prepare_vn2_gap_3d,
        "n_obs_per_cent": 5,
        "description": "v_n{2}ab two-subevent integrated",
    },
    "vn2_gap_poi": {
        "core_fn": _wrap_vn2_gap_poi,
        "prepare_data_2d": prepare_vn2_gap_poi_2d,
        "prepare_data_3d": prepare_vn2_gap_poi_3d,
        # The 3D prepare selects the POI and the reference itself: callers
        # pass the unselected container (see container_for_prepare).
        "selects_species": True,
        "n_obs_per_cent": 5,
        "description": "v_n{2} of identified particles, two subevents, separate reference",
    },
    "vn2_single_diff_pT": {
        "core_fn": _poi_core(2, 'h_major'),
        "prepare_data_2d": _poi_prepares(2)[0],
        "prepare_data_3d": _poi_prepares(2)[1],
        "selects_species": True,
        "n_obs_per_cent": None,  # depends on n_pT bins
        "description": "v_n{2} pT-differential",
    },
    "vn2_single_diff_eta": {
        "core_fn": _poi_core(2, 'h_major'),
        "prepare_data_2d": _poi_prepares(2)[0],
        "prepare_data_3d": _poi_prepares(2)[1],
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n{2} eta-differential",
    },
    "vn2_gap_diff_pT": {
        "core_fn": _wrap_vn2_gap_diff_pT,
        "prepare_data_2d": prepare_vn2_gap_diff_pT_2d,
        "prepare_data_3d": _prepare_vn2_gap_diff_3d,
        "n_obs_per_cent": None,
        "description": "v_n{2}ab pT-differential",
    },
    "vn2_gap_diff_eta": {
        "core_fn": _wrap_vn2_gap_diff_eta,
        "prepare_data_2d": prepare_vn2_gap_diff_eta_2d,
        "prepare_data_3d": _prepare_vn2_gap_diff_3d,
        "n_obs_per_cent": None,
        "description": "v_n{2}ab eta-differential",
    },
    "vn4_single": {
        "core_fn": _poi_core(4, 'integrated'),
        "prepare_data_2d": _poi_prepares(4)[0],
        "prepare_data_3d": _poi_prepares(4)[1],
        "selects_species": True,
        "n_obs_per_cent": 5,
        "description": "v_n{4} single-acceptance integrated",
    },
    "vn4_single_diff_pT": {
        "core_fn": _poi_core(4, 'h_major'),
        "prepare_data_2d": _poi_prepares(4)[0],
        "prepare_data_3d": _poi_prepares(4)[1],
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n{4} pT-differential",
    },
    "vn4_single_diff_eta": {
        "core_fn": _poi_core(4, 'h_major'),
        "prepare_data_2d": _poi_prepares(4)[0],
        "prepare_data_3d": _poi_prepares(4)[1],
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n{4} eta-differential",
    },
    "vn6_single_diff_pT": {
        "core_fn": _poi_core(6, 'h_major'),
        "prepare_data_2d": _poi_prepares(6)[0],
        "prepare_data_3d": _poi_prepares(6)[1],
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n{6} pT-differential (particle of interest; generating-function sums)",
    },
    "vn6_single_diff_eta": {
        "core_fn": _poi_core(6, 'h_major'),
        "prepare_data_2d": _poi_prepares(6)[0],
        "prepare_data_3d": _poi_prepares(6)[1],
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n{6} eta-differential (particle of interest; generating-function sums)",
    },
    "vn8_single_diff_pT": {
        "core_fn": _poi_core(8, 'h_major'),
        "prepare_data_2d": _poi_prepares(8)[0],
        "prepare_data_3d": _poi_prepares(8)[1],
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n{8} pT-differential (particle of interest; generating-function sums)",
    },
    "vn8_single_diff_eta": {
        "core_fn": _poi_core(8, 'h_major'),
        "prepare_data_2d": _poi_prepares(8)[0],
        "prepare_data_3d": _poi_prepares(8)[1],
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n{8} eta-differential (particle of interest; generating-function sums)",
    },
    "vn4_gap": {
        "core_fn": _wrap_vn4_gap,
        "prepare_data_2d": prepare_vn4_gap_2d,
        "prepare_data_3d": prepare_vn4_gap_3d,
        "n_obs_per_cent": 5,
        "description": "v_n{4}AABB two-subevent integrated",
    },
    "yield_dNch_deta": {
        "core_fn": _wrap_yield,
        "prepare_data_2d": prepare_yield_2d,
        "prepare_data_3d": prepare_yield_3d,
        "n_obs_per_cent": 1,
        "description": "dNch/dη, dN/dy, multiplicity (eta-integrated average)",
    },
    "yield_dNch_deta_per_eta": {
        "core_fn": _wrap_yield_per_eta,
        "prepare_data_2d": prepare_yield_2d_per_eta,
        "prepare_data_3d": prepare_yield_3d_per_eta,
        "n_obs_per_cent": None,  # depends on n_eta bins
        "description": "dN/deta(eta) or dN/dy(y) per bin (eta bins, or y bins of one assumed mass)",
    },
    "spectra_invariant_yield": {
        "core_fn": _wrap_spectra,
        "empty_error_fn": spectra_empty_error,
        "prepare_data_2d": _spectrum_form(prepare_spectra_2d),
        "prepare_data_3d": _spectrum_form(prepare_spectra_3d),
        "n_obs_per_cent": None,
        "description": "Invariant yield dN/(2π pT dpT dη), or d2N/(dpT dy) (value_type dN_dpT_dy)",
    },
    "mean_pt": {
        "core_fn": _wrap_mean_pt,
        "prepare_data_2d": prepare_mean_pt_2d,
        "prepare_data_3d": prepare_mean_pt_3d,
        "n_obs_per_cent": 1,
        "description": "Mean transverse momentum ⟨pT⟩",
    },
    "vn8_single": {
        "core_fn": _core_vn8_exact,
        "prepare_data_2d": prepare_vn8_single_2d,
        "prepare_data_3d": prepare_vn8_single_3d,
        "n_obs_per_cent": 2,
        "description": "v_n{8} integrated (exact distinct-particle sums; missing harmonics: 1/M_eff terms dropped)",
    },
    "vn6_single": {
        "core_fn": _core_vn6_exact,
        "prepare_data_2d": prepare_vn6_single_2d,
        "prepare_data_3d": prepare_vn6_single_3d,
        "n_obs_per_cent": 2,
        "description": "v_n{6} integrated (exact distinct-particle sums; missing harmonics: 1/M_eff terms dropped)",
    },
    "vn2_sp_diff_pT": {
        "one_block": "undefined",
        "core_fn": _wrap_vn2_sp_diff,
        "prepare_data_2d": prepare_vn2_sp_diff_2d,
        "prepare_data_3d": prepare_vn2_sp_diff_3d,
        "n_obs_per_cent": None,
        "description": "scalar-product differential v_n(pT){SP}",
        "selects_species": True,
    },
    "vn2_sp_diff_pT_means": {
        "core_fn": _wrap_vn2_sp_diff_means,
        "prepare_data_2d": prepare_vn2_sp_diff_2d,
        "prepare_data_3d": prepare_vn2_sp_diff_3d,
        "n_obs_per_cent": None,
        "description": "scalar-product differential v_n(pT){SP}, JETSCAPE pair-normalized form",
        "selects_species": True,
    },
    "vn2_sp_diff_eta": {
        "one_block": "undefined",
        "core_fn": _wrap_vn2_sp_diff,
        "prepare_data_2d": prepare_vn2_sp_diff_2d,
        "prepare_data_3d": prepare_vn2_sp_diff_3d,
        "n_obs_per_cent": None,
        "description": "scalar-product differential v_n(eta){SP}",
        "selects_species": True,
    },
    "vn2_sp_diff_eta_means": {
        "core_fn": _wrap_vn2_sp_diff_means,
        "prepare_data_2d": prepare_vn2_sp_diff_2d,
        "prepare_data_3d": prepare_vn2_sp_diff_3d,
        "n_obs_per_cent": None,
        "description": "scalar-product differential v_n(eta){SP}, JETSCAPE pair-normalized form",
        "selects_species": True,
    },
    "v1_even_factorization": {
        "core_fn": _core_v1_even,
        "prepare_data_2d": prepare_v1_even_2d,
        "prepare_data_3d": prepare_v1_even_3d,
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "rapidity-even directed flow v1^even (factorized v11 pair matrix)",
    },
    "v1_odd_sp_diff_eta": {
        "one_block": "undefined",
        "core_fn": _wrap_v1_odd,
        "prepare_data_2d": None,        # boost-invariant 2D has no rapidity-odd flow
        "prepare_data_3d": prepare_v1_odd_3d,
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "rapidity-odd directed flow v1(eta) or v1(y) (eta-odd charged reference, sign convention)",
    },
    "vn2_ep_diff_eta": {
        "core_fn": _wrap_vn2_ep_diff_eta,
        "prepare_data_2d": None,
        "prepare_data_3d": prepare_vn2_ep_diff_3d,
        "n_obs_per_cent": None,
        "description": "event-plane differential v_n(eta){EP} (PHOBOS v2(eta) exception)",
    },
    "vn2_ep_diff_pT": {
        "core_fn": _wrap_vn2_ep_diff_pT,
        "prepare_data_2d": None,
        "prepare_data_3d": prepare_vn2_ep_diff_pT_3d,
        "n_obs_per_cent": None,
        "description": "event-plane differential v_n(pT){EP}",
    },
    "vn3_ep": {
        "core_fn": _wrap_vn3_ep,
        "prepare_data_2d": None,
        "prepare_data_3d": prepare_vn3_single_3d_ep,
        "n_obs_per_cent": 1,
        "description": "event-plane v3 integrated (STAR 2013qio v3(cent))",
    },
    "vn2_ep": {
        "core_fn": _wrap_vn2_ep,
        "prepare_data_2d": None,
        "prepare_data_3d": prepare_vn2_single_3d_ep,
        "n_obs_per_cent": 1,
        "description": "event-plane v2 integrated (fallback for event_plane records)",
    },
    "radial_flow": {
        "core_fn": _wrap_radial_flow,
        "prepare_data_2d": prepare_radial_flow_2d,
        "prepare_data_3d": prepare_radial_flow_3d,
        "n_obs_per_cent": None,
        "description": "v0, v0(pT), normalized [pT]-spectrum covariance (two subevents; one value per pT bin)",
    },
    "vn2_sp": {
        "core_fn": _wrap_vn2_sp,
        "prepare_data_2d": _sp_integrated(prepare_vn2_sp_diff_2d),
        "prepare_data_3d": _sp_integrated(prepare_vn2_sp_diff_3d),
        "n_obs_per_cent": 5,
        "description": "scalar-product v_n{SP} (JETSCAPE3D convention)",
        "selects_species": True,
    },
    "rho_vn2_pT": {
        "core_fn": _wrap_rho_vn2_pT,
        "prepare_data_2d": prepare_rho_vn2_pT_2d,
        "prepare_data_3d": prepare_rho_vn2_pT_3d,
        "n_obs_per_cent": 1,
        "description": "rho(v_n^2, [pT]) = cov(v_n^2, [pT]) / sqrt(var(v_n^2) c_k), or cov_n",
    },
    "mode_coupling": {
        "core_fn": _wrap_mode_coupling,
        "prepare_data_2d": prepare_mode_coupling_2d,
        "prepare_data_3d": prepare_mode_coupling_3d,
        "n_obs_per_cent": None,
        "description": "linear and mode-coupled v_k, C_{k,nm(l)}, chi_{k,nm(l)}, rho_{k,nm(l)} (one value "
                       "per pT bin)",
    },
    "flow_vector_fluct": {
        "core_fn": _wrap_fvf,
        "prepare_data_2d": prepare_fvf_2d,
        "prepare_data_3d": prepare_fvf_3d,
        "n_obs_per_cent": None,
        "description": "pT-dependent flow-vector fluctuations: v_n{2}/v_n[2], r_n, A_n^f, M_n^f (per POI pT bin)",
    },
    "vn_mixed_plane": {
        "core_fn": _wrap_vn_mixed_plane,
        "prepare_data_2d": prepare_vn_mixed_plane_2d,
        "prepare_data_3d": prepare_vn_mixed_plane_3d,
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n relative to a lower-order plane (mixed harmonic, scalar-product analog of STAR's EP)",
    },
    "vn2_eta_partner": {
        "core_fn": _wrap_vn2_partner,
        "prepare_data_2d": _prepare_vn2_partner('2d'),
        "prepare_data_3d": _prepare_vn2_partner('3d'),
        "n_obs_per_cent": None,
        "description": "v_n{2}(eta): reference of the bin's side, normalized by its partner region (ALICE)",
    },
    "rnn_decorrelation": {
        "core_fn": _wrap_rnn,
        "prepare_data_2d": _prepare_rnn('2d'),
        "prepare_data_3d": _prepare_rnn('3d'),
        "n_obs_per_cent": None,
        "description": "r_{n|n}(eta): opposite- over same-side correlation with a reference at +-|eta_ref|",
    },
    "vn2_pair_deta": {
        "core_fn": _wrap_pair_deta,
        "prepare_data_2d": _prepare_pair_deta('2d'),
        "prepare_data_3d": _prepare_pair_deta('3d'),
        "n_obs_per_cent": None,
        "description": "v_n^2{2}(Delta eta): <cos n(phi_1 - phi_2)> of the charged pairs in each |Delta eta| bin",
    },
    "tn_four_plane": {
        "core_fn": _wrap_tn,
        "prepare_data_2d": _prepare_tn('2d'),
        "prepare_data_3d": _prepare_tn('3d'),
        "n_obs_per_cent": None,
        "description": "T_n{ba; dc}: four-plane correlator, scalar-product analog (STAR, particle level)",
    },
    "vn_3x2pc": {
        "core_fn": _wrap_vn_3x2pc,
        "prepare_data_2d": prepare_vn_3x2pc_2d,
        "prepare_data_3d": prepare_vn_3x2pc_3d,
        "selects_species": True,
        "n_obs_per_cent": None,
        "description": "v_n of the POI from three two-particle correlations (3x2PC): sqrt(c_AB c_AC / c_BC)",
    },
    "plane_corr_sp": {
        "core_fn": _wrap_plane_corr,
        "prepare_data_2d": prepare_plane_corr_2d,
        "prepare_data_3d": prepare_plane_corr_3d,
        "n_obs_per_cent": None,
        "description": "symmetry-plane correlations <cos(sum c_i n_i Phi_i)>, scalar-product method (subevents)",
    },
    "plane_corr_ge": {
        "core_fn": _wrap_plane_corr_ge,
        "prepare_data_2d": prepare_plane_corr_ge_2d,
        "prepare_data_3d": prepare_plane_corr_ge_3d,
        "n_obs_per_cent": None,
        "description": "symmetry-plane correlations <cos(sum c_i n_i Psi_i)>, Gaussian Estimator (one window)",
    },
    "pT_fluct": {
        "core_fn": _wrap_pT_fluct,
        "prepare_data_2d": prepare_pT_fluct_2d,
        "prepare_data_3d": prepare_pT_fluct_3d,
        "n_obs_per_cent": 1,
        "description": "two-particle pT correlator sqrt(<dpTi dpTj>)/<pT>",
    },
    "dET_deta": {
        "core_fn": _wrap_dET,
        "prepare_data_2d": prepare_dET_2d,
        "prepare_data_3d": prepare_dET_3d,
        "n_obs_per_cent": 1,
        "description": "transverse energy per unit eta (grid only)",
    },
    "pT_moments": {
        "core_fn": _wrap_pt_moments,
        "prepare_data_2d": prepare_pt_moments_2d,
        "prepare_data_3d": prepare_pt_moments_3d,
        "n_obs_per_cent": 1,
        "description": "higher moments of the event-by-event mean pT: c_n, k2, k3, gamma, Gamma, kappa "
                       "(analysis.pt_moments)",
    },
    "femtoscopy": {
        "core_fn": _wrap_femtoscopy,
        "prepare_data_2d": prepare_femtoscopy_2d,
        "prepare_data_3d": prepare_femtoscopy_3d,
        "selects_species": True,
        "description": "identical-pion radii from per-event HBT pair sums (analysis.hbt)",
    },
    "event_fraction": {
        "core_fn": _wrap_event_fraction,
        "prepare_data_2d": prepare_event_fraction,
        "prepare_data_3d": prepare_event_fraction,
        "n_obs_per_cent": 1,
        "description": "the fraction of the cross section in a class (multiplicity distributions in classes)",
    },
    "multi_cumulant": {
        "core_fn": _wrap_multi_cumulant,
        "prepare_data_2d": prepare_multi_cumulant_2d,
        "prepare_data_3d": prepare_multi_cumulant_3d,
        "n_obs_per_cent": 1,
        "description": "multi-particle cumulants, standard or three-subevent method: c_n{2k}, nc_n{2k}, v_n{2k}, "
                       "ratios, sc, nsc, ac, nac (analysis.multi_cumulants)",
    },
    "sc_mn": {
        "core_fn": _wrap_sc,
        "prepare_data_2d": prepare_sc_2d,
        "prepare_data_3d": prepare_sc_3d,
        "n_obs_per_cent": 1,
        "description": "Symmetric cumulant SC(n,m) single-acceptance, integrated",
    },
    "nac_mn": {
        "core_fn": _wrap_nac,
        "prepare_data_2d": prepare_nac_2d,
        "prepare_data_3d": prepare_nac_3d,
        "n_obs_per_cent": 1,
        "description": "Event-plane correlation NAC(n,m) subevent, integrated",
    },
}


# ── combinations of cumulant orders ──────────────────────────────────────────
#
# A record with ``cumulant_combination`` (dispatcher.combination_terms) is
# computed from its terms, each an ordinary v_n{2k} record run through its own
# prepare and core on the same events: the combination is formed inside the
# jackknife, so its error carries the correlation of the orders.

def _combination_value(kind, v, scale):
    if kind == 'ratio':
        out = v[0] / v[1] if v[1] != 0 and np.isfinite(v[1]) else np.nan
    elif kind == 'difference':
        out = v[0] - v[1]
    elif kind == 'square':
        out = np.sign(v[0]) * v[0] * v[0]
    elif kind in ('mean_flow', 'flow_fluctuation'):
        # v{2}^2 = <v>^2 + sigma^2, v{4}^2 = <v>^2 - sigma^2 (signed squares
        # of the signed v{2}, v{4}; a signed root of the result)
        s2, s4 = (np.sign(x) * x * x for x in v)
        half = 0.5 * (s2 + s4 if kind == 'mean_flow' else s2 - s4)
        out = np.sign(half) * np.sqrt(abs(half))
    else:                                  # gamma1: v{2}, v{4}, v{6}
        v2, v4, v6 = v
        den = v2 ** 2 - v4 ** 2
        out = -6.0 * np.sqrt(2.0) * v4 ** 2 * (v4 - v6) / den ** 1.5 if den > 0 else np.nan
    return out * scale


def _prepare_combination(dim):
    def prepare(container, params):
        comb = params['cumulant_combination']
        terms = []
        for t in comb['terms']:
            entry = PIPELINE_DISPATCH[t['key']]
            fn = entry[f'prepare_data_{dim}']
            c = container if dim == '2d' else container_for_prepare(container, t['params'], entry)
            terms.append(fn(c, t['params']))
        # metadata ride along (the jackknife masks only per-event arrays)
        return {'terms': terms, 'keys': [t['key'] for t in comb['terms']], 'kind': comb['kind'],
                'scale': comb['scale'],
                'harmonics': tuple(int(t['params'].get('harmonic', 2)) for t in comb['terms'])}
    prepare.__name__ = f'prepare_cumulant_combination_{dim}'
    return prepare


def _core_cumulant_combination(data, w):
    """One value: the combination of the terms' v_n{2k} (harmonic-major
    cores, each term's harmonic at index n - 1)."""
    vals = []
    for key, d, h in zip(data['keys'], data['terms'], data['harmonics']):
        out = np.atleast_1d(PIPELINE_DISPATCH[key]['core_fn'](d, w))
        vals.append(float(out[h - 1]) if len(out) >= h else np.nan)
    return np.array([_combination_value(data['kind'], vals, data['scale'])])


PIPELINE_DISPATCH['vn_cumulant_combination'] = {
    "core_fn": _core_cumulant_combination,
    "prepare_data_2d": _prepare_combination('2d'),
    "prepare_data_3d": _prepare_combination('3d'),
    # receives the unselected container; each term selects its own
    "selects_species": True,
    "n_obs_per_cent": 1,
    "description": "v_n{2k} combination (ratio, difference, gamma1, mean flow, flow fluctuation, square) of "
                   "several orders or harmonics",
}


# Quantities that count particles; every other key is normalized.
ABSOLUTE_KEYS = {'yield_dNch_deta', 'yield_dNch_deta_per_eta', 'spectra_invariant_yield', 'dET_deta'}


def _charged_estimator(container):
    """(grid, charge factor) whose acceptance sums give the physical
    charged multiplicity: a plain grid x2 when it holds positives only, a
    species collection's combined grid likewise, else its charged species
    summed (MultiSpeciesGrid.select, cached on the container)."""
    from analysis.qvector import MultiSpeciesGrid
    if isinstance(container, MultiSpeciesGrid):
        if container.combined is not None:
            g = container.combined
            return g, 2.0 if getattr(g, 'positives_only', True) else 1.0
        g = getattr(container, '_charged_estimator_grid', None)
        if g is None:
            g = container.select({'species': 'charged'})
            container._charged_estimator_grid = g
        return g, 1.0
    return container, 2.0 if getattr(container, 'positives_only', True) else 1.0


def estimator_multiplicity_3d(container, eta_ranges, pt_range=(None, None)):
    """Per-event charged multiplicity in a centrality estimator's
    acceptance on a 3D container (cut cells by overlap; per particlization:
    over nsamples), for percentile ranking, its Poisson smearing and
    threshold normalizations, and classes in track count.  (Until November
    2026 percentile classes counted the stored particles: half the charged
    count on a positives-only grid, the first species of a collection
    without a combined grid -- ranks unchanged, but the Poisson width and a
    threshold's N_trk scale off.)"""
    g, cf = _charged_estimator(container)
    lo = 0.0 if pt_range[0] is None else pt_range[0]
    hi = 1e9 if pt_range[1] is None else pt_range[1]
    m = np.zeros(g.n_events)
    for emin, emax in eta_ranges:
        a = g.acceptance_fractional(emin, emax, lo, hi) if hasattr(g, 'acceptance_fractional') \
            else g.acceptance(emin, emax, lo, hi)
        m += a[:, 0].real
    return cf * m / np.maximum(np.asarray(g.nsamples, dtype=np.float64), 1e-30)


PION_MASS = 0.13957


def estimator_transverse_mass(container, eta_ranges, pt_range=(None, None), mass=PION_MASS, is_2d=False):
    """Per event (sum m_T, sum m_T^2) of the charged particles in a
    centrality estimator's acceptance, m_T = sqrt(pT^2 + mass^2) with one
    assumed mass for every track (ALICE's E_T estimator: the pion mass).
    Cells a window cuts count with their overlap (uniform in eta, and in
    pT^2); a cell's m_T at its mean pT in the event when the container
    stores sum pT per cell (sum_pt), else at its mean pT^2 (uniform in
    pT^2: 0.5% high for a toy spectrum falling across 0.1 GeV cells); per
    particlization (over nsamples), with the charged multiplicity's charge
    factor."""
    from analysis.qvector import _overlap_fractions, _pt_squared
    lo = 0.0 if pt_range[0] is None else float(pt_range[0])
    hi = 1e9 if pt_range[1] is None else float(pt_range[1])
    if is_2d:
        idx, cf = charged_species_indices(getattr(container, 'pdg_ids', None))
        idx = list(idx)
        edges = np.asarray(container.pt_bin_edges, dtype=float)
        c = container.Qn[:, idx, 0, :].real                          # (ev, species, pT)
        spt = getattr(container, 'sum_pt', None)
        spt = None if spt is None else np.asarray(spt)[:, idx, :]
        ns = np.asarray(container.nsamples, dtype=float)
    else:
        g, cf = _charged_estimator(container)
        if getattr(g, 'rapidity_binned', False) or getattr(g, 'pt_integrated', False):
            raise ValueError("an E_T estimator needs an eta-binned grid with pT bins")
        edges = np.asarray(g.pt_edges, dtype=float)
        c = g.Qn[..., 0].real                                         # (ev, eta, pT)
        spt = getattr(g, 'sum_pt', None)
        ns = np.asarray(g.nsamples, dtype=float)
    fp = np.asarray(_overlap_fractions(edges, lo, hi, _pt_squared), dtype=float)
    mt_c = np.sqrt(0.5 * (edges[:-1] ** 2 + edges[1:] ** 2) + mass ** 2)
    if spt is not None:          # per event and cell: m_T at the cell's mean pT
        with np.errstate(divide='ignore', invalid='ignore'):
            mpt = np.where(c > 0, np.asarray(spt, dtype=float) / np.where(c > 0, c, 1.0), 0.0)
        mt = np.where(c > 0, np.sqrt(mpt ** 2 + mass ** 2), 0.0)
    else:
        mt = np.broadcast_to(mt_c, c.shape)
    t1, t2 = c * mt, c * mt ** 2
    s1 = np.zeros(len(ns))
    s2 = np.zeros(len(ns))
    for emin, emax in eta_ranges:
        if is_2d:
            jac = _make_jacobian_list(container.pt_centers, container.masses, emin, emax)[idx, :] \
                / (2.0 * container.rap_max)
            w = jac * fp[np.newaxis, :]
        else:
            fe = np.asarray(_overlap_fractions(g.eta_edges, emin, emax), dtype=float)
            w = fe[:, np.newaxis] * fp[np.newaxis, :]
        s1 += np.einsum('eij,ij->e', t1, w)
        s2 += np.einsum('eij,ij->e', t2, w)
    return cf * s1 / np.maximum(ns, 1e-30), cf * s2 / np.maximum(ns, 1e-30)


ESTIMATOR_SUMS = ('count', 'transverse_mass')


def estimator_variable(container, params, is_2d):
    """The per-event variable of a record whose estimator sums transverse
    mass (centrality.estimator.sum: transverse_mass; ALICE's E_T in the TPC),
    else None (the charged multiplicity).  It is E_T in units of m~ = sum m_T^2
    / sum m_T over the sample: a Poisson count of that mean has E_T's
    compound-Poisson relative variance, sum m_T^2 / (sum m_T)^2, so the
    Poisson centrality weights smear it as the detector sums fluctuate;
    ranking follows E_T."""
    est = params.get('cent_estimator') or {}
    kind = est.get('sum', 'count') if isinstance(est, dict) else 'count'
    if kind not in ESTIMATOR_SUMS:
        raise ValueError(f"centrality.estimator.sum {kind!r} (one of {', '.join(ESTIMATOR_SUMS)})")
    if kind == 'count':
        return None
    s1, s2 = estimator_transverse_mass(container, params.get('cent_eta_ranges') or [],
                                       params.get('cent_pT_range') or (None, None),
                                       float(est.get('mass', PION_MASS)), is_2d)
    tot = float(np.sum(s1))
    if not tot > 0:
        raise ValueError("E_T estimator: no particles in its acceptance")
    return s1 * tot / float(np.sum(s2))


def _unit_weights(grid):
    """The grid with a charge-symmetry scaling undone.

    A positives-only grid selected as 'charged' (or a 'p' grid as
    'p + pbar') is scaled by grid.charge_factor.  Absolute quantities need
    that; normalized ones -- flow coefficients, correlations, mean pT and
    its fluctuations -- do not, and their self-correlation terms assume
    unit-weighted particles, so on a scaled grid they come out biased
    (v_n{4}, the event-plane amplitudes, the scalar-product v_n(eta) and pT
    fluctuations by factors up to ~6; tests/test_charge_scaled_grids.py).
    """
    cf = getattr(grid, 'charge_factor', 1.0)
    if cf == 1.0 or not isinstance(grid, QGridData):
        return grid
    from analysis.qvector import _scale_grid
    out = _scale_grid(grid, 1.0 / cf)
    out.charge_factor = 1.0
    for nm in ('pt_integrated', 'mass'):
        if hasattr(grid, nm):
            setattr(out, nm, getattr(grid, nm))
    return out


# Cores that return one value per differential bin, not [v_1..v_N] per bin:
# run_pipeline and the toy harness index them by bin alone.
SINGLE_ROW_KEYS = frozenset({
    'vn2_ep', 'vn3_ep', 'mean_pt', 'yield_dNch_deta', 'yield_dNch_deta_per_eta',
    'spectra_invariant_yield', 'dET_deta', 'sc_mn', 'nac_mn', 'radial_flow',
    'vn_cumulant_combination', 'v1_even_factorization', 'rho_vn2_pT', 'mode_coupling',
    'plane_corr_sp', 'plane_corr_ge', 'flow_vector_fluct', 'vn_mixed_plane', 'vn2_eta_partner', 'rnn_decorrelation',
    'tn_four_plane', 'vn_3x2pc', 'multi_cumulant', 'pT_moments', 'event_fraction', 'femtoscopy',
    'vn2_pair_deta',
})


def container_for_prepare_2d(qv, params):
    """The 2D container a record's prepare receives.  With ``species_nmax``
    (iEBE-MUSIC standard output: Lambda and K0 to n = 6, every charged row
    to 10), Qn truncated to the lowest highest harmonic of the rows the
    record's species selects ('charged' or no species: the charged rows), so
    a harmonic a row does not store is missing -- dropped from coincidence
    terms with a note, or refused, as on any container without it -- never
    read as Q_n = 0.  The charged reference of an identified record is cut
    with it (no record needs more of those species)."""
    nmax = getattr(qv, 'species_nmax', None)
    if nmax is None:
        return qv
    species = (params.get('particle_id') or {}).get('species') or 'charged'
    idx, _cf, found = resolve_species_on_axis(species, getattr(qv, 'pdg_ids', None))
    rows = list(idx) if found and idx else list(range(len(nmax)))
    n = min(int(nmax[i]) for i in rows)
    if n >= qv.Qn.shape[2] - 1:
        return qv
    import dataclasses
    return dataclasses.replace(qv, Qn=qv.Qn[:, :, :n + 1, :], species_nmax=[min(int(m), n) for m in nmax])


def container_for_prepare(container, params, entry):
    """The 3D container a prepare receives: species-selected by the record's
    particle_id, or unselected for entries that select species themselves
    (``selects_species``: a POI and a reference of different species)."""
    if entry.get('selects_species'):
        return container
    return container.select(params.get('particle_id'))


def _on_unit_weights(prepare):
    def wrapped(grid, params):
        return prepare(_unit_weights(grid), params)
    wrapped.__name__ = prepare.__name__
    wrapped.__doc__ = prepare.__doc__
    return wrapped


for _key, _entry in PIPELINE_DISPATCH.items():
    if _key not in ABSOLUTE_KEYS and _entry.get('prepare_data_3d') is not None:
        _entry['prepare_data_3d'] = _on_unit_weights(_entry['prepare_data_3d'])


def _with_charge_average(entry):
    """Absolute quantities of a charge average ((h+ + h-)/2, particle_id.
    charge_average) are half of the sum the species selection returns; a
    detector-level one (efficiency_corrected: false with detector_efficiency)
    is efficiency x the corrected quantity."""
    def tag(prepare):
        if prepare is None:
            return None

        def wrapped(container, params):
            d = prepare(container, params)
            if isinstance(d, dict):
                d['_charge_average'] = bool(params.get('charge_average'))
                d['_detector_efficiency'] = float(params.get('detector_efficiency') or 1.0)
            return d
        wrapped.__name__, wrapped.__doc__ = prepare.__name__, prepare.__doc__
        return wrapped
    core = entry['core_fn']

    def core_fn(data, w):
        out = core(data, w)
        if not isinstance(data, dict):
            return out
        # (h+ + h-)/2, and a detector-level quantity: efficiency x N.
        factor = (0.5 if data.get('_charge_average') else 1.0) * data.get('_detector_efficiency', 1.0)
        return out * factor if factor != 1.0 else out
    core_fn.__name__, core_fn.__doc__ = core.__name__, core.__doc__
    entry['prepare_data_2d'] = tag(entry.get('prepare_data_2d'))
    entry['prepare_data_3d'] = tag(entry.get('prepare_data_3d'))
    entry['core_fn'] = core_fn


for _key in ABSOLUTE_KEYS:
    _with_charge_average(PIPELINE_DISPATCH[_key])


def get_pipeline_entry(registered_key):
    """Look up a registered key in PIPELINE_DISPATCH.

    Returns the entry dict, or None if not found.
    """
    return PIPELINE_DISPATCH.get(registered_key)
