# Simulation input interface

How to plug **any** simulation code into the analysis pipeline.

The pipeline never reads simulation files directly.  Everything downstream —
dispatch, kinematic cuts from curated records, centrality weights, cumulant
cores, jackknife — operates on one of two in-memory containers.  Getting your
sim data into a container is the only integration step.

The way to do that for data you keep or distribute is a **simulation
package** (§4): a small directory shipped with the data, whose manifest
names an adapter module (maintained outside this repository) that returns
the container arrays.  `run_pipeline.py --sim-package <dir>` then needs no
configuration in this repository.

---

## 1. The two container contracts

### QVectorData — "2D" boost-invariant  (`analysis/qvector.py`)

| field | shape | meaning |
|-------|-------|---------|
| `Qn` | `(n_events, n_species, n_harm, n_pt)` complex | slot 0 = counts Q₀; slots 1..n = Σ e^{inφ}; accumulated per event/species/pT-bin |
| `pt_bin_edges` | `(n_pt+1,)` | pT grid (any edges; production JETSCAPE uses `PTCUTS`) |
| `masses`, `species_names` | `(n_species,)` | species table; row order defines species indices |
| `nsamples` | `(n_events,)` | oversample count per event (1 if none) |
| `rap_max` | float | half-width of the rapidity plateau |
| `sum_pt` *(opt.)* | `(n_events, n_species, n_pt)` | Σ pT per cell — enables mean-pT |

**Assumption:** particles are flat in *rapidity* over `|y| < rap_max`.
η acceptances from experimental records are applied analytically through the
Jacobian dy/dη.  Use this container when your sim is boost-invariant or you
only trust its rapidity distribution.

### QGridData — "3D" explicit pseudorapidity

| field | shape | meaning |
|-------|-------|---------|
| `Qn` | `(n_events, n_eta, n_pt, n_harm)` complex | same slot convention, binned on an η×pT grid |
| `eta_edges`, `pt_edges` | | rectangular grid edges |
| `cent_mult` | `(n_events,)` | per-event multiplicity for centrality sorting |
| `nsamples` | `(n_events,)` | oversampling (divides counts) |
| `sum_pt` *(opt.)* | `(n_events, n_eta, n_pt)` | Σ pT per cell |

**Assumptions:** unit-weighted particles (dQ0 = Q0); disjoint η subevents have
zero self-correlation (this is what makes longitudinal-decorrelation studies
possible).  No boost-invariance assumed.

**Rapidity-binned species grids.**  An identified-species grid may be binned
in rapidity y instead of η: it gives `y_edges` instead of `eta_edges`
(the species mass comes from its PDG code).  A y window of that mass slices
it directly; an η window is mapped per pT cell, y = asinh(pT sinh η / mT),
with fractional cell weights for yields, spectra, ⟨pT⟩, E_T and particle-of-
interest sums (whose weight enters with power 1), and with whole cells by
their mapped centre where unit weights are needed (pT fluctuations, flow of
the grid's own sample).  Self-pairs of a POI with the charged reference
(an η grid) are the expected overlap, the POI weights times the fraction of
each cell inside the reference window.  Grids of different masses are not
summed (a record needing such a sum is skipped); a rapidity-binned grid is
never a reference, and the `combined` charged grid is η-binned.

**Precision.**  `Qn` may be stored as complex64 (half the memory); window
sums accumulate in complex128/float64.

---

## 2. Universal input: particle lists

Any sim that can dump per-event particle records integrates in ~10 lines:

```python
events = [dict(pt=..., phi=..., species_idx=..., eta=...),   # per event
          ...]        # 'y' also accepted; the other coordinate is derived

from analysis.converters import (
    particles_to_qvector_data, particles_to_qgrid_data)

qv = particles_to_qvector_data(
    events,
    pt_edges=np.arange(0, 10.01, 0.2),   # your grid
    rap_max=1.0,                          # your plateau half-width
    species_names=['pion', 'kaon', 'proton'],
    masses=[0.13957, 0.49368, 0.93827],
)

grid = particles_to_qgrid_data(
    events,
    eta_edges=np.linspace(-7, 7, 141),
    pt_edges=np.geomspace(0.05, 50, 61),
)
```

Notes
- `species_idx` indexes into `masses`/row order; keep it stable across runs.
- Provide either `y` or `eta` per particle; conversion is exact
  (`y_to_eta` / `eta_to_y` round-trip at machine precision).
- Positive-charges-only samples are fine: the flow prepares apply the
  charge factor CF²-consistently (self-correlation terms included).

## 3. Native-format shortcut

If your format already stores *accumulated* Q-vectors (like JETSCAPE's
`Qns_*.npy`), skip particle lists:

```python
qv = QVectorData.from_2d_npy(qn_path, nsamples_path, pt_bin_edges,
                             rap_max=1.0)      # layout: (δf, ev, sp, harm, pT)
```

The existing loaders (`analysis/simulation_data.load_3d_grid`,
`scripts/compute_flow_vn.cut_qvectors`) serve as reference implementations
for writing a native reader.

## 4. Simulation packages

A package is a directory, usually next to the data, holding
`simulation.yaml` and whatever the adapter needs (cross-section tables, the
design, a README for people).  Implementation: `analysis/sim_package.py`;
working example: [soft-sector-sim-adapters](https://github.com/mluzum/soft-sector-sim-adapters)
(`sim_adapters/iebe_music.py` reads merged iEBE-MUSIC campaigns;
`campaigns/zr96c2/` is the package of an A=96 isobar campaign).

### Manifest (`simulation.yaml`, format 1)

```yaml
format_version: 1
name: zr96c2                      # used in output provenance
title: "..."                      # optional, for people
container: 2d                     # 2d -> QVectorData, 3d -> QGridData
data_root: ../merged              # relative to this file; --data-root overrides
adapter:
  module: sim_adapters.iebe_music # importable module implementing the API below
  repo: soft-sector-sim-adapters  # checkout directory name, used to find it
  options: {xsec_table: cross_sections_a96.csv}   # keyword args of open_simulation
systems:                          # record groups the data may be compared to
  - {reaction: Ru Ru, energy_gev: 200}
  - {reaction: Zr Zr, energy_gev: 200}
  # asymmetric systems (3D): the frame and the beam moving toward +eta,
  # e.g. {reaction: p Pb, energy_gev: 5020, frame: nn_cms, forward_beam: p}
  # (records in another frame are mapped into it: analysis/frames.py)
variants: [Grad22, CE, PTB]       # or null; e.g. delta f models
design: {file: design.csv, id_column: label}   # optional; id's trailing integer = design point
selection:                        # optional default record selection for run_campaign.py and
                                  # check_sim_package.py, in run_pipeline option names (run_pipeline.py
                                  # itself does not read it: its selection is its own options)
  type: [flow_vn, particle_yields, particle_spectra]
  reaction: '^(Ru\+Ru|Zr\+Zr)$'
  energy: 200
software: {...}                   # optional pins written by the adapter repo's deploy tool
```

`systems` uses the normalized reaction names of `_normalize_reaction` in
`run_pipeline.py` ("Au Au", "Pb Pb", "Ru Ru", ...); record groups of other
systems are skipped.

### Adapter API (version 1)

```python
API_VERSION = 1
def open_simulation(data_root, package_dir, **options) -> sim
sim.design_points() -> list[int]
sim.load(design_point, variant) -> dict          # container arrays
sim.anchor(design_point) -> anchor spec or None  # optional
sim.source_files(design_point) -> list[path]     # optional
```

The adapter imports numpy and its own readers, never this repository.
`load` returns the container fields of §1 as plain arrays:

- 2D: `Qn`, `pt_bin_edges` (n_pt+1), `masses`, `species_names`,
  `nsamples`, `rap_max`; optional `pdg_ids`, `sum_pt`, `sum_pt2`, `sum_mT`,
  `cent_mult`, `event_weights`, `species_nmax`, `species_charge`.  With
  `pdg_ids`, exact charges are resolved per row; a row with PDG id 0,
  "other charged" (every charged final particle not in another row: Sigma+-,
  nuclei, ...), makes the axis an exact decomposition, and 'charged' is
  then the sum of every row with a charge (otherwise pi + K + p).  K0_S is
  (K0 + K0bar)/2 when the axis has 311 and -311.  `species_nmax` is the
  highest harmonic stored per row (Qn above it must be zero: not stored); a
  record of a species with a lower one sees the container truncated there
  (iEBE-MUSIC standard output: 6 for Lambda and K0).  `species_charge` is
  checked against the PDG ids (the PDG-0 row: non-zero).  `hbt` (optional,
  femtoscopy records): a dict of per-event HBT pair sums, `num` [E, R, K,
  F, nq] (sum over the like-sign pairs i != j of a row of species, in a
  single-particle K_T bin and lab azimuth bin, of cos(q.dx~), each particle
  at (x_out - beta_T t, x_side, z) in its own LCMS), `pairs` [E, R, K, F]
  (sum over the row's species of N (N - 1)), `N` [E, Sp, K, F], `species`
  (PDG), `rows` [R, Sp], `kt_edges`, `phi_edges` (-pi .. pi), `q` [nq, 3]
  GeV (out, side, long) = magnitude x direction (`q_directions`,
  `q_magnitudes`, `q_shell_edges`), `q_weight` (the d^3q of each point) and
  `y_cut`; raw over the oversamples like `Qn` (the iEBE-MUSIC standard
  output's section 9; analysis/hbt.py);
- 3D: `Qn`, `eta_edges`, `pt_edges`, `cent_mult`, `nsamples`,
  `positives_only` (required: it sets the charge factor); optional
  `event_weights`, `sum_pt`, `sum_pt2`, `sum_ET`.  Several species:
  `{"species": {pdg: <3D dict>}, "combined": <3D dict> or None}`; a
  species grid binned in rapidity gives `y_edges` instead of `eta_edges`
  (§1).  `Qn`, `sum_pt`, `sum_ET` are sums over the oversamples of each
  event, `nsamples` their number; `sum_ET` is Σ E sinθ = Σ E/cosh η.
  `hbt` (optional, top level in either form; femtoscopy records): the 2D
  block in bins of the pions' rapidity, `y_edges` [Y + 1] in place of
  `y_cut`, `num` [E, R, Y, K, F, nq], `pairs` [E, R, Y, K, F], `N` [E, Sp,
  Y, K, F]: each y bin's own pairs (S never added across y bins, as across
  azimuth bins), with t and z of each pion in its own LCMS.  A record's
  rapidity window must lie on the edges (STAR: −1, −0.5, 0, 0.5, 1);
  eta windows are not computed on 3D.
  Harmonics the container does not store: v_n{2} of such n gives NaN;
  v_n{4}, v_n{6}, v_n{8} drop the self-correlation terms that need Q_2n,
  Q_3n, Q_4n (of relative order 1/M_eff, with a printed note); SC(m,n)
  needing Q_{m+n} is skipped.
  Spectra bins wholly outside the container's pT range give NaN; a bin
  inside it without particles gives 0 with the error of one particle.

Anything else goes under `meta`; `meta['event_ids']` (one id per event, in
container order) makes the jackknife blocks follow the event ids (block b:
id % n_blocks == b), so that with common random numbers the replicates of
different design points delete the same seeds (`run_pipeline --jk-blocks`).
Unknown keys are refused, as are
non-finite values, negative or complex counts, wrong edge lengths and
non-positive `nsamples`.  `anchor` returns anything `resolve_anchor`
accepts (the coverage of the loaded events in the total cross section;
§"Centrality anchor" in AGENTS.md); `--cent-anchor` overrides it.

`event_weights` (finite, > 0) are importance weights: a campaign that
simulates each drawn event with a probability P gives it w = 1/P, and the
pipeline weights every event average and the centrality percentiles with
it (each event counts as w events).  Such an adapter's `anchor` gives the
campaign's exact total as `{"n_ref": N}` (the collided draws in the whole
cross section; the coverage is then sum w / N, which may exceed 1 when the
heavy weights fluctuate up: N is kept, so the central classes stay exact and
the most peripheral events fall beyond 100%), and `covered_cent` when no
events were accepted beyond that centrality.  Physically empty events
(a collision without freeze-out) are returned as events without particles,
with their weight; events that were lost (failed jobs) are not events, and
their weight belongs to the survivors of their selection bin (iebe_music
does this).  Species grids of a 3D collection carry the same weights.

The adapter module is searched for in this order: `--adapter-path`,
`$SIM_ADAPTERS_PATH`, `<package>/software/<adapter.repo>` (where the
package's `setup.sh` clones it), `<adapter.repo>` next to this repository's
checkout, then installed modules.

### Running

```bash
python scripts/check_sim_package.py <package>          # contract check + summary
python scripts/run_pipeline.py --sim-package <package> --design-point 5 --variant CE \
    --type flow_vn particle_yields --reaction '^Ru\+Ru$' --energy 200 --output dp0005_CE.h5
```

Records kept outside this repository (preliminary results, records being
vetted) join a run with `--extra-records DIR` (same `<type>/` layout);
records marked `status: preliminary` need `--include-preliminary`.

The output's file attrs record `sim_package_*` (name, manifest, data root,
adapter module/file/version/commit, analysis commit), `variant` and
`pipeline_argv`.  Each system group holds `values`, `errors`, `covariance`
(block jackknife over events) and `labels`, the experimental points per
record (`exp_<k>`), and the same points aligned with the labels
(`exp_values`, `exp_errors`, `label_record`; NaN where a record's points
cannot be matched one-to-one).
`empty_error` is the part of `errors` (and of the covariance's diagonal)
that the jackknife replicates cannot show: a spectra point in which the
class holds no particle is 0 in every replicate, and has the yield of one
particle as its error; 0 for all other points.
`jk_undefined` counts the replicates in which a point is undefined although
the full sample defines it: everything it rests on lies in the deleted
block, and its error is too small (scalar-product v_n: made undefined).
A point that only events outside its centrality class define (their Poisson
class weights are tiny, never 0) is NaN: the class's own events, those with
at least a tenth of its largest weight, hold no particle for it.

A whole campaign, then one table for emulation:

```bash
python scripts/run_campaign.py --sim-package <package> --out-dir runs/ --jobs 8
python scripts/collect_campaign.py runs/ --output table.h5
```

`run_campaign.py` runs one pipeline process per (design point, variant) with
the manifest's `selection`, and skips runs whose arguments, source files,
selected records and pipeline code are unchanged (the last two from
`run_pipeline.py --print-fingerprint`, stored in each output as
`records_fingerprint` / `code_fingerprint`), so rerunning it after new data
or record corrections computes only what changed.  `--ignore-code-changes`
keeps outputs made with older code.  Each job runs with one BLAS thread
(the parallelism comes from `--jobs`) and `NUMPY_MADVISE_HUGEPAGE=0` (numpy's
transparent-huge-page requests stall large runs in memory compaction once
the page cache is full); set both for a single `run_pipeline.py` run too.
`collect_campaign.py` writes runs × observables (`values`, `errors`),
the aligned experimental points and the design parameters.

For emulator training it also summarizes each observable's model
precision across the runs (`observables/undefined_fraction`,
`median_rel_error`, `median_error_ratio` = model error / experimental
error) and writes a selection, `observables/selected` with
`observables/rejected_by`.  Selection is by whole observable, never by
point: an emulator needs every observable at every design point, and
dropping the points where the model is sparse would bias the training set
toward high-multiplicity regions of parameter space.  By default an
observable undefined in any run (no pairs, no particles) or without an
experimental point is rejected; `--max-error-ratio R` also rejects those
whose median model error exceeds R times the experimental error
(`--max-rel-error`, `--max-undefined`, `--keep-without-data` adjust the
rest).  Values are not changed: the per-point jackknife errors belong in
the emulator (as heteroscedastic noise) and in the likelihood.

```bash
python scripts/collect_campaign.py runs/ --output table.h5 --max-error-ratio 0.5
```

### Ratios between systems

`observable_ratios` records (e.g. v₂{2} in Ru+Ru over Zr+Zr) name their
numerator and denominator records (`numerator_record`,
`denominator_record`, a repository path with an optional `#<document
index>`).  `scripts/compute_ratios.py` computes them from two simulation
sets: the numerators on one, the denominators on the other.  The two sets
are two design points of one package (e.g. Ru-like and Zr-like nuclear
parameters) or two different packages (e.g. Xe+Xe over Pb+Pb, or one
system at two energies for `ratio_type: energy_ratio`):

```bash
python scripts/compute_ratios.py \
    --num-package <package> --num-design-point 12 --num-variant CE \
    --den-package <package> --den-design-point 40 --den-variant CE \
    --reaction 'Ru\+Ru and Zr\+Zr' --output ratios.h5
python scripts/compute_ratios.py \
    --num-package <Pb+Pb 5.02 TeV package> --num-design-point 0 \
    --den-package <Pb+Pb 2.76 TeV package> --den-design-point 0 \
    --ratio-type energy_ratio --output energy_ratios.h5
```

Ratios within one system take one set on both sides, which compute_ratios
runs once: `ratio_type: centrality_ratio` (each class over a reference
class, `denominator_class`) and `rapidity_ratio` (one class, two eta or y
windows), e.g. ATLAS's O+O spectra over the 70-80% spectrum, or at
mid over forward rapidity.  Their `side_normalization` {pT: {min, max}}
divides each side's spectrum by its yield over that pT range before the
ratio, in every jackknife replicate, so the ratio compares shapes:

```bash
python scripts/compute_ratios.py \
    --num-package <O+O package> --num-design-point 3 \
    --den-package <O+O package> --den-design-point 3 \
    --reaction '^O O' --output oo_within.h5
```

Each side is computed at the ratio record's centrality classes and, for a
ratio vs pT or eta, in the ratio's bins, which may differ from the binning
of the side's own table (ALICE's 5.02/2.76 TeV ratios of v_n are in other
classes and pT bins than its v_n tables).  The ratio's experimental points
are aligned per class and bin.

Each side is an ordinary pipeline run that stores its jackknife replicates
(`run_pipeline.py --save-jackknife-replicates`).  The ratio's error is a
joint block jackknife (replicate k removes block k from both samples).  For
independent samples it reproduces independent-error propagation where both
sides are well measured.  For paired samples (common random numbers, same
event order) it also captures their correlation; a self-ratio is exactly 1
with zero error.  A detector-level side is computed as the corrected
quantity when the ratio declares `efficiency_cancels: true`.  Ratios whose
sides are composite (double ratios), spectator-plane or detector-level
distributions are listed with the reason and skipped.  The output holds the
ratios, their covariance, both sides' values and the record's own data
points aligned by centrality class.

## 5. Without a package

```bash
python scripts/run_pipeline.py \
    --type flow_vn particle_yields particle_spectra mean_pT \
    --reaction "Au Au" --energy 200 --sim 2d \
    --output results.h5
```

The built-in `--sim 2d|3d` readers (JETSCAPE `Qns_*.npy`, JETSCAPE3D HDF5)
take their paths from `config/sim_paths.yaml`; every kinematic cut,
centrality definition and method comes from the curated record side.

## 6. Validating your converter

Run the toy-MC suite against *your* container: generate events with known
flow (`analysis/toy_mc.ToyGenConfig`), push them through **your** converter
instead of `make_qvector_data`, and call `evaluate()`.  If injected v₂ is
recovered within jackknife errors, your container is wired correctly.
`tests/test_toy_mc_*.py` double as executable documentation.
