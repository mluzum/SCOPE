"""Identical-pion femtoscopy from per-event HBT sums.

The iEBE-MUSIC standard output (the simulation chain's
docs/standard_output.md, section 9) can carry, for every event, the pair
sums of the like-sign pions of each (row of species, single-particle K_T
bin, lab azimuth bin) at fixed points q of the particle's own LCMS:

    num = sum over pairs i != j of cos(q . dx~) = |S(q)|^2 - N,
    S(q) = sum_i exp(i (q_out a_i + q_side b_i + q_long c_i) / hbarc),
    a = x_out - beta_T t,  b = x_side,  c = z      (free-streaming invariant)

with pairs = N (N - 1).  A set of events gives

    C(q) - 1 = sum_ev (w / nsamples^2) sum_F num / sum_ev (w / nsamples^2) sum_F pairs

(pairs per real event; w the class weight, importance weights included).
Azimuth bins are summed as these real values, never by adding S across them
(out and side are per particle); K_T bins may be summed.  The q points are
13 directions of a half-sphere (the 26-point Lebedev rule) times |q|
magnitudes, each with its d^3q weight, so a weighted fit to the points
stands for the experiments' binned 3D fits, and the Lebedev-weighted
average over directions gives C(|q_LCMS|) for 1D (Levy) fits.

The records' fits (fit.function): 'gaussian_3d' (lambda free or fixed,
R_out^2, R_side^2, R_long^2 and the record's cross terms) and 'levy_1d'
(1 + lambda exp(-(R |q| / hbarc)^alpha)), over the record's |q| range,
without Coulomb (the experiments remove it) or a background.  lambda is
not computed: the per-particle LCMS gives radii within 1-3% of exact pair
kinematics and lambda 1-8% higher (the chain's docs/notes/hbt_sums.md).

Azimuthally sensitive HBT (a record's ``azimuthal`` block): every event's
azimuth bins weighted by exp(-i m (Phi_F - Psi_n)), m = 0 and n, Psi_n from
the event's charged-particle flow vector in the record's plane window;
the m = n components corrected for the lab bin width (sinc(n dPhi / 2), the
experiments' HHLW correction); the correlation function rebuilt at angles
phi relative to the plane, num(phi) = N_0 + 2 Re N_n e^{i n phi} (and the
pair counts likewise), the radii fitted at each angle, and their Fourier
coefficients R^2_{mu,n} = <R^2_mu(phi) cos(n phi)> (sin for out-side),
R^2_mu(phi) = R^2_{mu,0} + 2 sum_n R^2_{mu,n} cos(n phi).

Pair K_T bins of a record: the model's single-particle bins (= K_T in the
smoothness approximation) whose edges coincide with the record's are
summed; a record bin that does not land on the model's edges, or a record
point (a tabulated <m_T> without edges), is interpolated linearly in m_T
between the fits of the model's bins at their pair-weighted <K_T>.

The boost-invariant (2D) container's sums cover one window |y| < y_cut,
whatever the record's: the radii do not depend on rapidity there.  A 3D
container carries the same sums in bins of the pions' rapidity
(HBTSums3D: num [E, R, Y, K, F, nq], ``y_edges``), each bin's pairs within
the bin as for the K_T and azimuth bins; a record's window, which must lie
on those edges (STAR: |y| < 0.5, 0.5 < y < 1, -1 < y < -0.5), sums its
bins, and the event plane and <pT> come from the 3D grids.  Away from
mid-rapidity the source need not be symmetric in z: the out-long cross term
R^2_ol (value R2_out_long) is computed there, and only there it can differ
from zero.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections import OrderedDict

import numpy as np

HBARC = 0.1973269804          # GeV fm
PION_MASS = 0.13957039

# like-sign pair types and the PDG species whose like-sign pairs they hold
PAIR_TYPES = {
    'pi+pi+': (211,),
    'pi-pi-': (-211,),
    'pi+-pi+-': (211, -211),           # pi+pi+ and pi-pi- pairs together
}
FIT_FUNCTIONS = ('gaussian_3d', 'levy_1d')
CROSS_TERMS = ('out_side', 'out_long', 'side_long')
GAUSSIAN_VALUES = {'R_out', 'R_side', 'R_long', 'R_out_over_R_side',
                   'R2_out', 'R2_side', 'R2_long', 'R2_out_side', 'R2_out_long'}
LEVY_VALUES = {'levy_R', 'levy_alpha'}
AZIMUTHAL_QUANTITIES = ('R2', 'R2_0', 'R2_n', 'ratio')
COMPONENTS = ('out', 'side', 'long', 'out_side', 'out_long')
NOT_COMPUTED = {
    'lambda': 'lambda is not computed: the sums (each particle in its own LCMS) give radii within 1-3% of '
              'exact pair kinematics but lambda 1-8% higher, and a fitted lambda depends on the q range',
    'R_inv': 'R_inv (a 1D fit in q_inv, the pair rest frame) is not computed: the stored q points are in '
             'the LCMS',
}


# ── the container block ──────────────────────────────────────────────────

@dataclasses.dataclass
class HBTSums:
    """Per-event HBT pair sums (one delta f variant of a standard-output
    file).  Shapes: num [E, R, K, F, nq] (sum over pairs i != j of cos),
    pairs [E, R, K, F] (sum over the row's species of N (N - 1)), N [E, Sp,
    K, F]; rows [R, Sp] membership; q [nq, 3] GeV (out, side, long) with
    q[i * n_mag + k] = q_magnitudes[k] q_directions[i]; q_weight [nq] the
    d^3q of each point (half of q-space)."""
    num: np.ndarray
    pairs: np.ndarray
    N: np.ndarray
    species: list
    rows: np.ndarray
    kt_edges: np.ndarray
    phi_edges: np.ndarray
    q: np.ndarray
    q_weight: np.ndarray
    q_directions: np.ndarray
    q_magnitudes: np.ndarray
    q_shell_edges: np.ndarray
    y_cut: float
    # the sums of several rapidity bins of a 3D container (HBTSums3D.window):
    # pairs within each bin, so pairs != N (N - 1) of the summed N
    binned: bool = dataclasses.field(default=False, repr=False)

    FIELDS = ('num', 'pairs', 'N', 'species', 'rows', 'kt_edges', 'phi_edges', 'q', 'q_weight',
              'q_directions', 'q_magnitudes', 'q_shell_edges', 'y_cut')

    def __post_init__(self):
        self.num = np.asarray(self.num)
        self.pairs = np.asarray(self.pairs, dtype=float)
        self.N = np.asarray(self.N, dtype=float)
        self.species = [int(s) for s in self.species]
        self.rows = np.asarray(self.rows).astype(int)
        for k in ('kt_edges', 'phi_edges', 'q', 'q_weight', 'q_directions', 'q_magnitudes', 'q_shell_edges'):
            setattr(self, k, np.asarray(getattr(self, k), dtype=float))
        self.y_cut = float(self.y_cut)
        self.validate()

    def validate(self):
        def need(ok, msg):
            if not ok:
                raise ValueError(f"HBT sums: {msg}")
        need(self.num.ndim == 5, f"num must be [E, R, K, F, nq], got shape {self.num.shape}")
        E, R, K, F, nq = self.num.shape
        sp = len(self.species)
        need(self.pairs.shape == (E, R, K, F), f"pairs shape {self.pairs.shape} != {(E, R, K, F)}")
        need(self.N.shape == (E, sp, K, F), f"N shape {self.N.shape} != {(E, sp, K, F)}")
        need(self.rows.shape == (R, sp) and set(np.unique(self.rows)) <= {0, 1}, "rows must be [R, Sp] of 0/1")
        need(np.all(self.rows.sum(axis=1) > 0), "a row without species")
        need(len(self.kt_edges) == K + 1 and np.all(np.diff(self.kt_edges) > 0), "kt_edges: K + 1 increasing")
        need(len(self.phi_edges) == F + 1 and np.all(np.diff(self.phi_edges) > 0)
             and abs(self.phi_edges[-1] - self.phi_edges[0] - 2 * np.pi) < 1e-6,
             "phi_edges: F + 1 increasing edges spanning 2 pi")
        nd, nm = len(self.q_directions), len(self.q_magnitudes)
        need(self.q.shape == (nq, 3) and nd * nm == nq, f"q [{nq}, 3] = {nd} directions x {nm} magnitudes")
        need(np.allclose(np.linalg.norm(self.q_directions, axis=1), 1.0), "q_directions must be unit vectors")
        need(np.allclose(self.q, (self.q_magnitudes[None, :, None] * self.q_directions[:, None, :]).reshape(-1, 3),
                         rtol=1e-9, atol=1e-12), "q must be q_magnitudes[k] q_directions[i] at i * n_mag + k")
        need(len(self.q_shell_edges) == nm + 1 and np.all(np.diff(self.q_shell_edges) > 0)
             and np.all((self.q_shell_edges[:-1] <= self.q_magnitudes) & (self.q_magnitudes <= self.q_shell_edges[1:])),
             "q_shell_edges: n_mag + 1 increasing edges around the magnitudes")
        need(self.q_weight.shape == (nq,) and np.all(self.q_weight > 0), "q_weight: one positive weight per q point")
        L = self.q_weight.reshape(nd, nm)
        need(np.allclose(L / L.sum(axis=0), (L / L.sum(axis=0))[:, :1], rtol=1e-6),
             "q_weight must factor into a direction weight times a shell volume")
        need(np.all(np.isfinite(self.num)) and np.all(np.isfinite(self.pairs)), "non-finite sums")
        need(np.all(self.pairs >= 0) and np.all(self.N >= 0), "negative pair or particle counts")
        if not self.binned:
            expect = np.einsum('rs,eskf->erkf', self.rows.astype(float), self.N * (self.N - 1.0))
            need(np.allclose(self.pairs, expect, rtol=1e-5, atol=0.5),
                 "pairs != sum over the row's species of N (N - 1)")
        need(self.y_cut > 0, "y_cut must be > 0")

    @property
    def n_events(self):
        return self.num.shape[0]

    def subset(self, idx):
        return dataclasses.replace(self, num=self.num[idx], pairs=self.pairs[idx], N=self.N[idx])

    def direction_weights(self):
        """The Lebedev weight of each direction (summing to 1)."""
        L = self.q_weight.reshape(len(self.q_directions), len(self.q_magnitudes))
        return L[:, 0] / L[:, 0].sum()

    def to_arrays(self, prefix='hbt_'):
        return {prefix + k: (np.asarray(getattr(self, k)) if k != 'y_cut' else np.float64(self.y_cut))
                for k in self.FIELDS}

    @classmethod
    def from_arrays(cls, arrays, prefix='hbt_'):
        if prefix + 'num' not in arrays:
            return None
        return cls(**{k: arrays[prefix + k] for k in cls.FIELDS})



@dataclasses.dataclass
class HBTSums3D:
    """The HBT sums of a 3D container: as HBTSums, in bins of the pions'
    rapidity (``y_edges`` [Y + 1]): num [E, R, Y, K, F, nq], pairs [E, R, Y,
    K, F], N [E, Sp, Y, K, F]; each bin's sums over its own pairs (never S
    added across y bins, as across azimuth bins).  ``window(lo, hi)`` gives
    the HBTSums of a record's window, which must lie on the edges."""
    num: np.ndarray
    pairs: np.ndarray
    N: np.ndarray
    species: list
    rows: np.ndarray
    kt_edges: np.ndarray
    phi_edges: np.ndarray
    y_edges: np.ndarray
    q: np.ndarray
    q_weight: np.ndarray
    q_directions: np.ndarray
    q_magnitudes: np.ndarray
    q_shell_edges: np.ndarray

    FIELDS = ('num', 'pairs', 'N', 'species', 'rows', 'kt_edges', 'phi_edges', 'y_edges', 'q', 'q_weight',
              'q_directions', 'q_magnitudes', 'q_shell_edges')

    def __post_init__(self):
        self.num = np.asarray(self.num)
        self.pairs = np.asarray(self.pairs, dtype=float)
        self.N = np.asarray(self.N, dtype=float)
        self.species = [int(s) for s in self.species]
        self.rows = np.asarray(self.rows).astype(int)
        self.y_edges = np.asarray(self.y_edges, dtype=float)
        self._windows = {}
        self.validate()

    def validate(self):
        def need(ok, msg):
            if not ok:
                raise ValueError(f"HBT sums (3D): {msg}")
        need(self.num.ndim == 6, f"num must be [E, R, Y, K, F, nq], got shape {self.num.shape}")
        E, R, Y, K, F, nq = self.num.shape
        need(self.pairs.shape == (E, R, Y, K, F), f"pairs shape {self.pairs.shape} != {(E, R, Y, K, F)}")
        need(self.N.shape == (E, len(self.species), Y, K, F),
             f"N shape {self.N.shape} != {(E, len(self.species), Y, K, F)}")
        need(len(self.y_edges) == Y + 1 and np.all(np.diff(self.y_edges) > 0), "y_edges: Y + 1 increasing")
        need(np.all(np.isfinite(self.num)) and np.all(np.isfinite(self.pairs)), "non-finite sums")
        need(np.all(self.pairs >= 0) and np.all(self.N >= 0), "negative pair or particle counts")
        need(self.rows.shape == (R, len(self.species)) and set(np.unique(self.rows)) <= {0, 1},
             "rows must be [R, Sp] of 0/1")
        expect = np.einsum('rs,esykf->erykf', self.rows.astype(float), self.N * (self.N - 1.0))
        need(np.allclose(self.pairs, expect, rtol=1e-5, atol=0.5),
             "pairs != sum over the row's species of N (N - 1), per y bin")
        self.window(self.y_edges[0], self.y_edges[-1])     # the rest: HBTSums of all bins

    @property
    def n_events(self):
        return self.num.shape[0]

    def subset(self, idx):
        return dataclasses.replace(self, num=self.num[idx], pairs=self.pairs[idx], N=self.N[idx])

    def direction_weights(self):
        L = self.q_weight.reshape(len(self.q_directions), len(self.q_magnitudes))
        return L[:, 0] / L[:, 0].sum()

    def window(self, lo, hi, tol=1e-6):
        """HBTSums of the rapidity window lo < y < hi (the sums of its bins;
        kept, so the records of one window share one copy).  A window off
        the edges is refused: a bin cannot be split."""
        lo, hi = float(lo), float(hi)
        i0 = np.flatnonzero(np.abs(self.y_edges - lo) < tol)
        i1 = np.flatnonzero(np.abs(self.y_edges - hi) < tol)
        if not (len(i0) and len(i1) and i1[0] > i0[0]):
            raise ValueError(f"femtoscopy: the window {lo:g} < y < {hi:g} is not on the HBT sums' rapidity "
                             f"edges {np.round(self.y_edges, 4).tolist()}")
        key = (int(i0[0]), int(i1[0]))
        hb = self._windows.get(key)
        if hb is None:
            sl = slice(*key)
            hb = HBTSums(num=self.num[:, :, sl].sum(axis=2, dtype=np.float64), pairs=self.pairs[:, :, sl].sum(axis=2),
                         N=self.N[:, :, sl].sum(axis=2), species=self.species, rows=self.rows,
                         kt_edges=self.kt_edges, phi_edges=self.phi_edges, q=self.q, q_weight=self.q_weight,
                         q_directions=self.q_directions, q_magnitudes=self.q_magnitudes,
                         q_shell_edges=self.q_shell_edges, y_cut=max(abs(lo), abs(hi)), binned=True)
            self._windows[key] = hb
        return hb


def lebedev_half_directions():
    """The 13 directions of half of the 26-point Lebedev rule (3 axes, 6
    face diagonals, 4 body diagonals) and their full-sphere weights (1/21,
    4/105, 27/840; summing to 1/2), in the chain's order."""
    s2, s3 = 1 / np.sqrt(2), 1 / np.sqrt(3)
    d = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
         (s2, s2, 0), (s2, -s2, 0), (s2, 0, s2), (s2, 0, -s2), (0, s2, s2), (0, s2, -s2),
         (s3, s3, s3), (s3, s3, -s3), (s3, -s3, s3), (s3, -s3, -s3)]
    w = [1 / 21] * 3 + [4 / 105] * 6 + [27 / 840] * 4
    return np.array(d, dtype=float), np.array(w)


DEFAULT_Q_MAGNITUDES = (0.005, 0.015, 0.025, 0.035, 0.045, 0.055, 0.065, 0.075, 0.085, 0.095,
                        0.12, 0.14, 0.16, 0.18, 0.20, 0.23, 0.26, 0.30, 0.40, 0.50)


def q_points(mags=DEFAULT_Q_MAGNITUDES):
    """The q points of the chain's layout for the given |q| magnitudes:
    {q, q_weight, q_directions, q_magnitudes, q_shell_edges} (shell edges
    midway between magnitudes, 0 below, symmetric above)."""
    m = np.asarray(mags, dtype=float)
    mid = 0.5 * (m[1:] + m[:-1])
    edges = np.concatenate([[0.0], mid, [m[-1] + (m[-1] - mid[-1])]])
    d, w = lebedev_half_directions()
    vol = 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
    return {'q': (m[None, :, None] * d[:, None, :]).reshape(-1, 3),
            'q_weight': (w[:, None] * vol[None, :]).reshape(-1),
            'q_directions': d, 'q_magnitudes': m, 'q_shell_edges': edges}


def pair_species(pair_type):
    try:
        return PAIR_TYPES[str(pair_type)]
    except KeyError:
        raise ValueError(f"femtoscopy pair_type {pair_type!r}: one of {', '.join(PAIR_TYPES)} "
                         "(identical pions; kaons and protons need final-state models)") from None


def select_row(hbt, pair_type):
    """The row of the sums holding the record's like-sign pairs: the row of
    exactly those species, else (a one-charge record) a row of both pion
    charges, which stands for either in a model without Coulomb or a charge
    asymmetry (mu_B ~ 0)."""
    want = set(pair_species(pair_type))
    sets = [{hbt.species[s] for s in np.flatnonzero(r)} for r in hbt.rows]
    for i, s in enumerate(sets):
        if s == want:
            return i
    if len(want) == 1:
        both = {abs(next(iter(want))), -abs(next(iter(want)))}
        for i, s in enumerate(sets):
            if s == both:
                return i
    raise ValueError(f"femtoscopy: no row of the HBT sums holds {pair_type} pairs (rows: {sets})")


# ── the record's specification ───────────────────────────────────────────

def _kt_of(x, variable, mass=PION_MASS):
    x = float(x)
    if variable == 'mT':
        if x < mass:
            raise ValueError(f"femtoscopy: m_T {x} below the pion mass")
        return float(np.sqrt(x * x - mass * mass))
    return x


@dataclasses.dataclass(frozen=True)
class FemtoSpec:
    """What a femtoscopy record computes (static; not masked per replicate)."""
    value: str
    fit: str
    q_min: float
    q_max: float
    cross: tuple
    kt_targets: tuple              # per output bin: ('merge', (model bins...)) or ('interp', kT)
    azimuthal: tuple | None        # (n, quantity, component, denominator, scale, angles, lambda_mode)


def spec_from_params(params):
    """FemtoSpec of a record from its measurement params (dispatcher
    extract_measurement_params: params['femtoscopy'])."""
    fm = params.get('femtoscopy') or {}
    value = params.get('value_type')
    if value in NOT_COMPUTED:
        raise ValueError(f"femtoscopy: {NOT_COMPUTED[value]}")
    fit = fm.get('fit') or {}
    fn = fit.get('function')
    if fn not in FIT_FUNCTIONS:
        raise ValueError(f"femtoscopy: fit.function {fn!r} (one of {', '.join(FIT_FUNCTIONS)})")
    az = fm.get('azimuthal')
    if fn == 'levy_1d' and value not in LEVY_VALUES:
        raise ValueError(f"femtoscopy: a levy_1d fit gives {sorted(LEVY_VALUES)}, not {value!r}")
    if fn == 'gaussian_3d' and value not in GAUSSIAN_VALUES:
        raise ValueError(f"femtoscopy: a gaussian_3d fit gives {sorted(GAUSSIAN_VALUES)}, not {value!r}")
    if az and fn != 'gaussian_3d':
        raise ValueError("femtoscopy: azimuthally sensitive radii come from gaussian_3d fits")
    q_max = float(fit.get('q_max', np.nan))
    q_min = float(fit.get('q_min', 0.0) or 0.0)
    if not (q_max > q_min >= 0):
        raise ValueError(f"femtoscopy: fit q range [{q_min}, {fit.get('q_max')}] (fit.q_max is required)")
    cross = tuple(sorted(fit.get('cross_terms') or ()))
    if not set(cross) <= set(CROSS_TERMS):
        raise ValueError(f"femtoscopy: cross_terms {list(cross)} (of {', '.join(CROSS_TERMS)})")
    for vt, term in (('R2_out_side', 'out_side'), ('R2_out_long', 'out_long')):
        if value == vt and term not in cross:
            raise ValueError(f"femtoscopy: {vt} needs fit.cross_terms {term}")
    azs = None
    if az:
        n = int(az.get('harmonic', 0))
        if n not in (2, 3):
            raise ValueError(f"femtoscopy: azimuthal harmonic {az.get('harmonic')!r} (2 or 3)")
        quant = az.get('quantity')
        if quant not in AZIMUTHAL_QUANTITIES:
            raise ValueError(f"femtoscopy: azimuthal quantity {quant!r} (one of {', '.join(AZIMUTHAL_QUANTITIES)})")
        comp = {'R2_out': 'out', 'R2_side': 'side', 'R2_long': 'long', 'R2_out_side': 'out_side',
                'R2_out_long': 'out_long'}.get(value)
        if comp is None:
            raise ValueError(f"femtoscopy: azimuthal records take value_type R2_out | R2_side | R2_long | "
                             f"R2_out_side | R2_out_long, not {value!r}")
        den = az.get('denominator')
        if quant == 'ratio' and den not in ('out', 'side', 'long'):
            raise ValueError(f"femtoscopy: a ratio needs azimuthal.denominator out | side | long, not {den!r}")
        angles = tuple(float(a) for a in (az.get('angles') or ()))
        if quant == 'R2' and not angles:
            raise ValueError("femtoscopy: R2 at angles needs the angle bins (dimensionality differential_phi)")
        lam = az.get('lambda', 'phi_average')
        if lam not in ('phi_average', 'free'):
            raise ValueError(f"femtoscopy: azimuthal.lambda {lam!r} (phi_average | free)")
        azs = (n, quant, comp, den, float(az.get('scale', 1.0)), angles, lam)
    return FemtoSpec(value=value, fit=fn, q_min=q_min, q_max=q_max, cross=cross,
                     kt_targets=tuple(fm.get('kt_targets') or ()), azimuthal=azs)


def kt_targets(pair_kt, model_edges, tol=1e-6):
    """Per output bin of a record, how the model gives it: ('merge', model
    bins) when the record's K_T bin lands on the model's edges, else
    ('interp', K_T) at the bin's centre or the record's point.  pair_kt:
    {'variable': kT | mT, 'bins': [(lo, hi), ...]} or {'points': [...]}."""
    var = pair_kt.get('variable', 'kT')
    edges = np.asarray(model_edges, dtype=float)
    out = []
    bins = pair_kt.get('bins')
    if bins is None:
        bins = [(p, p) for p in pair_kt.get('points') or ()]
    if not bins:
        raise ValueError("femtoscopy: no pair K_T range, bins or points")
    for lo, hi in bins:
        klo, khi = _kt_of(lo, var), _kt_of(hi, var)
        if khi > klo:
            ilo = np.flatnonzero(np.abs(edges - klo) < tol)
            ihi = np.flatnonzero(np.abs(edges - khi) < tol)
            if len(ilo) and len(ihi) and ihi[0] > ilo[0]:
                out.append(('merge', tuple(range(int(ilo[0]), int(ihi[0])))))
                continue
            target = 0.5 * (klo + khi)
        else:
            target = klo
        if not edges[0] <= target <= edges[-1]:
            raise ValueError(f"femtoscopy: K_T {target:.3f} outside the sums' K_T range "
                             f"[{edges[0]}, {edges[-1]}]")
        out.append(('interp', float(target)))
    return out


# ── fits ─────────────────────────────────────────────────────────────────

_COMP_INDEX = {'out': 1, 'side': 2, 'long': 3, 'out_side': 4, 'out_long': 5, 'side_long': 6}


def gaussian_3d(p, q):
    """lambda exp(-sum_ij R2_ij q_i q_j / hbarc^2); p = [lambda, R2_o, R2_s,
    R2_l, R2_os, R2_ol, R2_sl] (fm^2), q [n, 3] GeV."""
    lam, oo, ss, ll, os_, ol, sl = p
    x = q / HBARC
    e = (oo * x[:, 0] ** 2 + ss * x[:, 1] ** 2 + ll * x[:, 2] ** 2
         + 2 * os_ * x[:, 0] * x[:, 1] + 2 * ol * x[:, 0] * x[:, 2] + 2 * sl * x[:, 1] * x[:, 2])
    return lam * np.exp(-e)


def fit_gaussian_3d(y, q, w, cross=(), lam=None):
    """Weighted least-squares fit of y = C - 1 at the points q (weights w,
    the d^3q of each point).  Returns p = [lambda, R2_o, R2_s, R2_l, R2_os,
    R2_ol, R2_sl] (cross terms not fitted stay 0; a given lambda is fixed);
    NaN where the fit cannot run."""
    from scipy.optimize import least_squares
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 8 or not np.any(y[ok] > 0):
        return np.full(7, np.nan)
    q, w, y = q[ok], w[ok], y[ok]
    sw = np.sqrt(w / w.max())
    free = [0] if lam is None else []
    free += [1, 2, 3] + [_COMP_INDEX[c] for c in cross]
    # start: lambda from the smallest |q|, radii from the 1/e fall along the axes
    qa = np.linalg.norm(q, axis=1)
    lam0 = float(np.clip(y[qa <= qa.min() * 1.0001].mean(), 0.05, 1.5)) if lam is None else float(lam)
    p0 = np.zeros(7)
    p0[0] = lam0
    for ax in range(3):
        on = np.abs(q[:, ax]) / np.maximum(qa, 1e-300) > 0.999
        r2 = []
        for qq, yy in zip(qa[on], y[on]):
            if 0.02 * lam0 < yy < 0.9 * lam0:
                r2.append(-np.log(yy / lam0) * (HBARC / qq) ** 2)
        p0[1 + ax] = float(np.median(r2)) if r2 else 10.0
    lo = np.array([0.0, 1e-4, 1e-4, 1e-4, -1e3, -1e3, -1e3])
    hi = np.array([3.0, 1e3, 1e3, 1e3, 1e3, 1e3, 1e3])

    def full(x):
        p = p0.copy()
        p[free] = x
        return p

    def res(x):
        return sw * (gaussian_3d(full(x), q) - y)

    x0 = np.clip(p0[free], lo[free] + 1e-9, hi[free] - 1e-9)
    try:
        r = least_squares(res, x0, bounds=(lo[free], hi[free]), x_scale='jac', xtol=1e-12, ftol=1e-12,
                          gtol=1e-12, max_nfev=2000)
    except Exception:
        return np.full(7, np.nan)
    return full(r.x)


def levy_1d(p, qm):
    lam, R, alpha = p
    return lam * np.exp(-np.abs(R * qm / HBARC) ** alpha)


def fit_levy_1d(y, qm, w):
    """Weighted fit of y = C(|q|) - 1 at the magnitudes qm (weights w, the
    shell volumes): p = [lambda, R (fm), alpha]."""
    from scipy.optimize import least_squares
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 4 or not np.any(y[ok] > 0):
        return np.full(3, np.nan)
    qm, w, y = qm[ok], w[ok], y[ok]
    sw = np.sqrt(w / w.max())
    lam0 = float(np.clip(y[np.argmin(qm)], 0.05, 1.5))
    fall = [(-np.log(yy / lam0)) ** 0.5 * HBARC / qq for qq, yy in zip(qm, y) if 0.05 * lam0 < yy < 0.9 * lam0]
    R0 = float(np.median(fall)) if fall else 5.0
    lo, hi = np.array([0.0, 0.01, 0.1]), np.array([3.0, 100.0, 2.0])
    best = None
    for a0 in (1.2, 1.8):
        try:
            r = least_squares(lambda p: sw * (levy_1d(p, qm) - y), [lam0, R0, a0], bounds=(lo, hi),
                              x_scale='jac', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best.x if best is not None else np.full(3, np.nan)


def signed_root(x):
    return np.sign(x) * np.sqrt(np.abs(x))


def gaussian_value(p, value):
    """A record's value from the fitted Gaussian parameters."""
    if value == 'R_out':
        return signed_root(p[1])
    if value == 'R_side':
        return signed_root(p[2])
    if value == 'R_long':
        return signed_root(p[3])
    if value == 'R_out_over_R_side':
        return signed_root(p[1]) / signed_root(p[2]) if p[2] != 0 else np.nan
    return p[_COMP_INDEX[value[3:]]]          # R2_out, R2_side, R2_long, R2_out_side, R2_out_long


# ── prepare and core ─────────────────────────────────────────────────────

class _Static:
    """Per-record constants of the prepared data (not an array, list or
    dict, so the replicate masking leaves it alone)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Context:
    """What the per-event sums need from a container: its nsamples, the
    event plane's flow vector Q_n (n, plane window) and the mean pT per K_T
    bin of the pair species (species, kt_edges; None if not available)."""

    def __init__(self, nsamples, plane, mean_pt):
        self.nsamples, self.plane, self.mean_pt = nsamples, plane, mean_pt


def _context_2d(qv):
    def mean_pt(species, kt_edges):
        pdg = list(getattr(qv, 'pdg_ids', None) or [])
        rows = [pdg.index(s) for s in species if s in pdg]
        return _mean_pt_per_bin(qv, rows, kt_edges) if rows else None
    return _Context(qv.nsamples, lambda n, plane: _plane_vectors(qv, n, plane), mean_pt)


def _plane_vectors_3d(grid, n, plane):
    """Q_n per event of the charged particles in the plane window on a 3D
    container (its charged grid, whole cells)."""
    from analysis.pipeline_dispatch import _charged_estimator
    eta = plane.get('eta') or (-1.0, 1.0)
    pt = plane.get('pT') or (0.0, 100.0)
    g, _cf = _charged_estimator(grid)
    if n >= g.n_harmonics:
        raise ValueError(f"femtoscopy: the container does not store Q_{n} for the event plane")
    return g.acceptance(eta[0], eta[1], pt[0], pt[1])[:, n]


def _mean_pt_per_bin_3d(grid, species, kt_edges, window):
    """Per event and K_T bin the mean pT of the pair species in the rapidity
    window, from a species collection's grids (whole cells: by the edges on
    a pion y grid, by their mapped centres on an eta grid; pT cells by their
    centres), or None without those grids or their sum_pt."""
    from analysis.qvector import MultiSpeciesGrid
    if not isinstance(grid, MultiSpeciesGrid):
        return None
    gs = [grid.grids.get(int(s)) for s in species]
    if any(g is None or getattr(g, 'sum_pt', None) is None for g in gs):
        return None
    cnt = spt = 0.0
    for g in gs:
        W = g.window_weights(window[0], window[1], var='y', mass=PION_MASS)
        cnt = cnt + np.einsum('eap,ap->ep', g.Qn[..., 0].real, W)
        spt = spt + np.einsum('eap,ap->ep', g.sum_pt, W)
    edges = np.asarray(gs[0].pt_edges, dtype=float)
    c = 0.5 * (edges[:-1] + edges[1:])
    out = np.full((cnt.shape[0], len(kt_edges) - 1), np.nan)
    for k in range(len(kt_edges) - 1):
        sel = (c >= kt_edges[k]) & (c < kt_edges[k + 1])
        if sel.any():
            n = cnt[:, sel].sum(axis=1)
            out[:, k] = np.where(n > 0, spt[:, sel].sum(axis=1) / np.where(n > 0, n, 1), np.nan)
    return out


def _plane_vectors(qv, n, plane):
    """Q_n per event of the charged particles in the plane window (eta
    Jacobian weights on the boost-invariant container; whole pT cells)."""
    from analysis.pipeline_dispatch import _bin_weights_2d
    from analysis.species import charged_species_indices
    eta = plane.get('eta') or (-1.0, 1.0)
    pt = plane.get('pT') or (0.0, 100.0)
    rows, _cf = charged_species_indices(getattr(qv, 'pdg_ids', None))
    if not rows:
        raise ValueError("femtoscopy: no charged particles for the event plane")
    if n >= qv.Qn.shape[2]:
        raise ValueError(f"femtoscopy: the container does not store Q_{n} for the event plane")
    J = _bin_weights_2d(qv, 'eta', [tuple(eta)], None)[0]            # [species, pt]
    c = 0.5 * (qv.pt_bin_edges[:-1] + qv.pt_bin_edges[1:])
    cells = (c >= pt[0]) & (c < pt[1])
    return np.einsum('esc,sc->e', qv.Qn[:, rows, n, :][:, :, cells], J[rows][:, cells])


def _mean_pt_per_bin(qv, species_rows, kt_edges):
    """Per event and K_T bin the mean pT of the row's species (sum_pt over
    count in the container's pT cells whose centres fall in the bin), or
    None without sum_pt."""
    if getattr(qv, 'sum_pt', None) is None:
        return None
    c = 0.5 * (qv.pt_bin_edges[:-1] + qv.pt_bin_edges[1:])
    cnt = qv.Qn[:, species_rows, 0, :].real.sum(axis=1)
    spt = qv.sum_pt[:, species_rows, :].sum(axis=1)
    out = np.full((qv.n_events, len(kt_edges) - 1), np.nan)
    for k in range(len(kt_edges) - 1):
        sel = (c >= kt_edges[k]) & (c < kt_edges[k + 1])
        if sel.any():
            n = cnt[:, sel].sum(axis=1)
            out[:, k] = np.where(n > 0, spt[:, sel].sum(axis=1) / np.where(n > 0, n, 1), np.nan)
    return out


def _orders(n, dphi, min_sinc=0.25, n_orders=3):
    """The harmonics m = n, 2n, 3n of the plane used to rebuild C(q, phi):
    each event's lab bins, rotated by its own Psi_n, sample the relative
    angle continuously (aliases average out over the random planes), so
    harmonics beyond the lab bins' Nyquist limit are measured; those whose
    bin-width factor sinc(m dphi / 2) falls below ``min_sinc`` are left out."""
    out = []
    for k in range(1, n_orders + 1):
        m = k * n
        x = m * dphi / 2
        if np.sin(x) / x >= min_sinc:
            out.append(m)
    return tuple(out)


def prepare_2d(qv, params):
    """Per-event sums of a femtoscopy record (pairs per real event: each
    event's sums over its nsamples^2), reduced to the record's K_T units (a
    merged record bin, or each model bin when a record bin is interpolated):
    A [E, U, nq] and P [E, U] summed over the azimuth bins; azimuthal records
    also Am [E, M, U, nq] and Pm [E, M, U], the Fourier components m = n,
    2n, 3n relative to the event's Psi_n (complex); PT [E, U] = P x <pT>
    for the pair-weighted <K_T> of each unit."""
    hb = getattr(qv, 'hbt', None)
    if hb is None:
        raise ValueError("femtoscopy: the container has no HBT sums (standard output with control_dict['hbt'])")
    return _prepare(_context_2d(qv), hb, params)


def prepare_3d(grid, params):
    """prepare_2d on a 3D container: the sums of the record's rapidity
    window (HBTSums3D.window: on the sums' y edges), the event plane from
    the charged grid and <pT> from the pion grids in the window."""
    hb3 = getattr(grid, 'hbt', None)
    if hb3 is None:
        raise ValueError("femtoscopy: the container has no HBT sums (a 3D container's 'hbt', rapidity-binned)")
    if not isinstance(hb3, HBTSums3D):
        raise ValueError("femtoscopy: a 3D container's HBT sums must be rapidity-binned (HBTSums3D)")
    ylo, yhi = (params.get('single_range') or {}).get('y') or (None, None)
    if ylo is None or yhi is None:
        raise ValueError("femtoscopy on a 3D container: the record's window must be a rapidity window "
                         "(kinematic_range.y) on the sums' y edges; eta windows are not computed on 3D")
    hb = hb3.window(ylo, yhi)
    ctx = _Context(grid.nsamples, lambda n, plane: _plane_vectors_3d(grid, n, plane),
                   lambda species, kt_edges: _mean_pt_per_bin_3d(grid, species, kt_edges, (ylo, yhi)))
    return _prepare(ctx, hb, params)


def _prepare(ctx, hb, params):
    fm = params.get('femtoscopy') or {}
    targets = kt_targets(fm['pair_kT'], hb.kt_edges)
    spec = spec_from_params(dict(params, femtoscopy=dict(fm, kt_targets=targets)))
    r = select_row(hb, fm.get('pair_type'))
    if spec.azimuthal is not None and spec.azimuthal[1] == 'R2' and len(targets) != 1:
        raise ValueError("femtoscopy: azimuthal R2 at angles is for one pair K_T range")
    units = []
    for kind, x in targets:
        if kind == 'merge':
            units.append(tuple(x))
        else:
            units.extend((k,) for k in range(len(hb.kt_edges) - 1))
    units = list(dict.fromkeys(units))
    dphi = float(np.mean(np.diff(hb.phi_edges)))
    orders = ()
    plane = None
    if spec.azimuthal is not None:
        orders = _orders(spec.azimuthal[0], dphi)
        plane = (fm.get('azimuthal') or {}).get('plane') or {}
    out = dict(_event_sums(ctx, hb, r, tuple(units), spec.azimuthal[0] if spec.azimuthal else None, orders,
                           plane, tuple(pair_species(fm.get('pair_type')))))
    centres = 0.5 * (hb.kt_edges[:-1] + hb.kt_edges[1:])
    out['static'] = _Static(spec=spec, units=tuple(units), unit_centre=np.array([centres[list(u)].mean() for u in units]),
                            q=hb.q.copy(), q_weight=hb.q_weight.copy(), n_dir=len(hb.q_directions),
                            n_mag=len(hb.q_magnitudes), q_mag=hb.q_magnitudes.copy(),
                            dir_weight=hb.direction_weights(), dphi=dphi, orders=orders)
    return out


_SUMS_CACHE = {'key': None, 'entries': {}}


def _event_sums(ctx, hb, r, units, n, orders, plane, species):
    """The per-event arrays of a record's K_T units (and, azimuthal, of
    its plane harmonic), shared by the records of one container that need
    the same ones (R_out, R_side and R_long of a table; the classes of a
    table split into records): one copy held, whatever the number of
    records.  The cache follows the container: another container empties
    it."""
    owner = (id(hb), id(ctx.nsamples))      # (a record's view of the container may truncate Qn, not these)
    if _SUMS_CACHE['key'] != owner:
        _SUMS_CACHE['key'] = owner
        _SUMS_CACHE['entries'] = {}
        _SUMS_CACHE['refs'] = (hb, ctx.nsamples)             # the ids stay valid while cached
    pkey = None if plane is None else (tuple(plane.get('eta') or ()), tuple(plane.get('pT') or ()))
    key = (r, units, n, orders, pkey, species)
    hit = _SUMS_CACHE['entries'].get(key)
    if hit is not None:
        return hit
    f = 1.0 / np.asarray(ctx.nsamples, dtype=float) ** 2
    num = np.stack([hb.num[:, r][:, list(u)].sum(axis=1, dtype=np.float64) for u in units], axis=1)  # [E,U,F,nq]
    pairs = np.stack([hb.pairs[:, r][:, list(u)].sum(axis=1) for u in units], axis=1)              # [E,U,F]
    out = {'A': np.einsum('e,eufq->euq', f, num), 'P': f[:, None] * pairs.sum(axis=2)}
    if n is not None:
        psi = np.angle(ctx.plane(n, plane)) / n
        phc = 0.5 * (hb.phi_edges[:-1] + hb.phi_edges[1:])
        ph = np.exp(-1j * np.asarray(orders)[None, :, None] * (phc[None, None, :] - psi[:, None, None]))  # [E,M,F]
        out['Am'] = np.einsum('e,emf,eufq->emuq', f, ph, num)
        out['Pm'] = np.einsum('e,emf,euf->emu', f, ph, pairs)
    mpt = ctx.mean_pt(species, hb.kt_edges)
    if mpt is not None:
        P_model = f[:, None] * hb.pairs[:, r].sum(axis=2)                              # [E, K]
        out['PT'] = np.stack([np.sum(P_model[:, list(u)] * np.nan_to_num(mpt[:, list(u)]), axis=1)
                              for u in units], 1)
        out['P_pt'] = np.stack([np.sum(P_model[:, list(u)] * np.isfinite(mpt[:, list(u)]), axis=1)
                                for u in units], 1)
    for a in out.values():
        a.setflags(write=False)                             # shared: cores must not modify their data
    _SUMS_CACHE['entries'][key] = out
    return out


_FIT_CACHE = OrderedDict()
_FIT_CACHE_SIZE = 512


def _cached(key_arrays, extra, fn):
    h = hashlib.blake2b(digest_size=20)
    for a in key_arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    h.update(repr(extra).encode())
    key = h.digest()
    if key in _FIT_CACHE:
        _FIT_CACHE.move_to_end(key)
        return _FIT_CACHE[key]
    val = fn()
    _FIT_CACHE[key] = val
    if len(_FIT_CACHE) > _FIT_CACHE_SIZE:
        _FIT_CACHE.popitem(last=False)
    return val


def _region(st, spec):
    qa = np.linalg.norm(st.q, axis=1)
    return (qa <= spec.q_max * (1 + 1e-9)) & (qa >= spec.q_min * (1 - 1e-9))


def _fit_unit(st, spec, a, p):
    """The fitted value of one K_T unit (class sums a [nq] or, azimuthal,
    (a0, an) and (p0, pn))."""
    if spec.azimuthal is not None:
        return _azimuthal_value(st, spec, a, p)
    if not p > 0:
        return np.nan
    y = a / p
    if spec.fit == 'levy_1d':
        Y = y.reshape(st.n_dir, st.n_mag)
        W = st.q_weight.reshape(st.n_dir, st.n_mag).sum(axis=0)
        yk = st.dir_weight @ Y
        sel = (st.q_mag <= spec.q_max * (1 + 1e-9)) & (st.q_mag >= spec.q_min * (1 - 1e-9))
        par = _cached([yk[sel], W[sel], st.q_mag[sel]], ('levy',),
                      lambda: fit_levy_1d(yk[sel], st.q_mag[sel], W[sel]))
        return par[1] if spec.value == 'levy_R' else par[2]
    m = _region(st, spec)
    par = _cached([y[m], st.q[m]], ('g3', spec.cross),
                  lambda: fit_gaussian_3d(y[m], st.q[m], st.q_weight[m], spec.cross))
    return gaussian_value(par, spec.value)


def _azimuthal_value(st, spec, a, p):
    """R^2_mu at angles, R^2_{mu,0}, R^2_{mu,n} or a ratio from the Fourier
    components a = (a0 [nq], am [M, nq]) and p = (p0, pm [M]) of the
    numerator and pair counts relative to the plane."""
    n, quant, comp, den, scale, angles, lam_mode = spec.azimuthal
    a0, am = a
    p0, pm = p
    if not p0 > 0:
        return np.full(max(len(angles), 1), np.nan) if quant == 'R2' else np.nan
    mm = np.asarray(st.orders, dtype=float)
    corr = (mm * st.dphi / 2) / np.sin(mm * st.dphi / 2)        # lab bin width (HHLW)
    am, pm = am * corr[:, None], pm * corr
    m = _region(st, spec)
    qkey = st.q[m]
    lam = None
    if lam_mode == 'phi_average':
        y0 = a0 / p0
        lam = _cached([y0[m], qkey], ('g3', spec.cross),
                      lambda: fit_gaussian_3d(y0[m], st.q[m], st.q_weight[m], spec.cross))[0]
    period = 2 * np.pi / n
    grid = tuple(np.arange(8) * period / 8)
    phis = angles if quant == 'R2' else grid

    def radii_at(phi):
        e = np.exp(1j * mm * phi)
        num = a0 + 2 * np.real(e @ am)
        den = p0 + 2 * np.real(e @ pm)
        y = num / den
        return _cached([y[m], qkey], ('g3', spec.cross, lam),
                       lambda: fit_gaussian_3d(y[m], st.q[m], st.q_weight[m], spec.cross, lam=lam))

    R = np.array([radii_at(ph) for ph in phis])                    # [angles, 7]
    ic = _COMP_INDEX[comp]
    if quant == 'R2':
        return R[:, ic]
    ph = np.asarray(grid)
    trig = np.sin(n * ph) if comp == 'out_side' else np.cos(n * ph)
    if quant == 'R2_0':
        return float(np.mean(R[:, ic]))
    cn = float(np.mean(R[:, ic] * trig))
    if quant == 'R2_n':
        return scale * cn
    d0 = float(np.mean(R[:, _COMP_INDEX[den]]))
    return scale * cn / d0 if d0 != 0 else np.nan


def core(data, w):
    """The record's values in one class: one per output bin (K_T bins or
    points; azimuthal R^2 at angles: one per angle)."""
    st = data['static']
    spec = st.spec
    w = np.asarray(w, dtype=float)
    A = np.einsum('e,euq->uq', w, data['A'])
    P = np.einsum('e,eu->u', w, data['P'])
    if spec.azimuthal is not None:
        Am = np.einsum('e,emuq->umq', w, data['Am'])
        Pm = np.einsum('e,emu->um', w, data['Pm'])
    pos = {u: i for i, u in enumerate(st.units)}

    def unit(u):
        i = pos[u]
        if spec.azimuthal is not None:
            return _fit_unit(st, spec, (A[i], Am[i]), (P[i], Pm[i]))
        return _fit_unit(st, spec, A[i], P[i])

    interp = None
    out = []
    for kind, x in spec.kt_targets:
        if kind == 'merge':
            v = unit(tuple(x))
        else:
            if interp is None:
                singles = [u for u in st.units if len(u) == 1]
                vals = np.array([np.atleast_1d(unit(u)) for u in singles])           # [K, n]
                idx = [pos[u] for u in singles]
                kt_pos = st.unit_centre[idx]
                if 'PT' in data:
                    num = np.einsum('e,eu->u', w, data['PT'])[idx]
                    den = np.einsum('e,eu->u', w, data['P_pt'])[idx]
                    kt_pos = np.where(den > 0, num / np.where(den > 0, den, 1), kt_pos)
                interp = (np.sqrt(kt_pos ** 2 + PION_MASS ** 2), vals)
            mt_pos, vals = interp
            mt = np.sqrt(x ** 2 + PION_MASS ** 2)
            v = np.array([_interp_extrap(mt, mt_pos, vals[:, j]) for j in range(vals.shape[1])])
        out.extend(np.atleast_1d(v).tolist())
    return np.asarray(out, dtype=float)


def _interp_extrap(x, xs, ys):
    """Linear interpolation; beyond the outermost points, the line through
    the last two (x stays within the sums' K_T edges)."""
    ok = np.isfinite(ys)
    xs, ys = np.asarray(xs)[ok], np.asarray(ys)[ok]
    if len(xs) == 0:
        return np.nan
    if len(xs) == 1:
        return float(ys[0])
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    if x <= xs[0]:
        i = 0
    elif x >= xs[-1]:
        i = len(xs) - 2
    else:
        return float(np.interp(x, xs, ys))
    return float(ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]))
