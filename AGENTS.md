# soft-sector-data-curation: developer guide

A curated database of soft-sector heavy-ion measurements, and a pipeline that
computes the same observables from simulations. User documentation is in
README.md, docs/sim_interface.md (simulation input) and docs/validation.md.

## Design principle

**The curated record drives everything.** Comparison code reads the
measurement parameters from the record, never from hard-coded values:
- the η and pT acceptance;
- the subevent definitions and gaps;
- the centrality estimator and its acceptance;
- the harmonic, method and species.

- A new observable means a curated record plus a computation function that
  reads it.
- A schema in `observables/` defines validation **and** the metadata a
  computation needs. For example, `particles: AB` with
  `subevents.{A,B}.kinematic_range` triggers a two-subevent v_n{2}; without
  `particles` it is a single-acceptance v_n{2}.
- `value_type` links a record to its column in the raw HEPData table.

Simulations enter only through the two containers (below). No code here
reads a simulation's own file format, except the built-in JETSCAPE readers
(`--sim 2d|3d`). Other formats come through simulation packages and
external adapters.

## Layout

```
observables/   schemas: _common.yaml (collision_system, particle_id, kinematic_range,
               reference), centrality.yaml, one file per observable type
data/<type>/   curated records, one multi-document YAML file per HEPData table (all computable)
hepdata_raw/   raw HEPData YAML by INSPIRE id (records/ins<id>/), PHOBOS tables, record_index.yaml
curation/      curation decisions used by several records (e.g. flow_reference.yaml)
analysis/      library: dispatcher, containers, cores, weights, jackknife, toy MC, sim packages
scripts/       command-line tools (see below)
config/        sim_paths.example.yaml (copy to the untracked sim_paths.yaml)
tests/         run_all.sh; each test file runs standalone and prints "N/M passed"
docs/          sim_interface.md, validation.md, jetscape3d_pTeta_format.txt
data_validation/jetscape_bayes/   record <-> JETSCAPE model matching layer (tested)
```

## Scripts

- Database:
  - `download_hepdata.py`: HEPData search and download; resumable.
  - `classify_tables.py`: draft candidate records in `data_candidates/`, which is untracked.
  - `validate.py`, `validate_metadata.py`, `audit_metadata.py`, `check_cent_order.py`: schema and consistency checks.
  - `import_manual.py`, `import_phobos_data.py`: data without a HEPData record.
  - `search_records.py`: selection, and manifests with stable `obs_<hash>` ids.
  - `build_database_yaml.py`, `export_for_analysis.py`: catalog and export.
  - `curate_*.py`, `transcribe_*.py`: provenance of specific records.
- Simulations:
  - `run_pipeline.py`: records → simulation → HDF5.
  - `compute_flow_vn.py`: one record.
  - `check_sim_package.py`, `run_campaign.py`, `collect_campaign.py` (runs x
    observables, plus a per-observable model-precision summary and a
    selection for emulator training, `analysis/observable_selection.py`:
    whole observables only, values unchanged).
  - `compute_ratios.py`: observable_ratios records from two simulation sets (or one, within a system)
    (linked numerator/denominator records, joint jackknife; `analysis/ratios.py`).
  - `plot_comparison.py`.

Run everything from the repository root: record paths are relative, as in
`data/<type>`.

## Records

Each YAML document has:
- `observable_type`, matching the schema file name;
- `inspire_id`, `version`, `hepdata_file`: the raw table;
- `value_type`: the table column; `dv_index` and `dv_average` select or
  average dependent variables;
- the schema's fields: `collision_system`, `centrality` (classes, estimator,
  η and pT), `kinematic_range`, `particle_id`, method fields.

Validate after every edit (`python scripts/validate.py data/`). Records are
the product. Never fix a value in code that belongs in a record.

Every paper in data/ was vetted against the paper (November 2026; checklist
in the private workbench).  `scripts/audit_metadata.py` compares each record
with its HEPData table (reaction, energy, centrality, windows, bins, header),
and `tests/test_audit_metadata.py` requires zero errors over data/: a
deliberate departure from HEPData's own labels (a mislabelled energy or
class, checked against the paper's figures) is stated in the record as
`hepdata_corrections` {energy | centrality | pT: reason}, which the audit
reports as a warning.  Warnings are informational.

**What goes in data/:** published records that compute and compare end to
end: resolve() dispatches them, their centrality classes are percentile
bins, and their experimental values load.  Ratio records qualify when both
linked sides do, and their link targets stay with them.  A result
published only as a ratio (BRAHMS p/pi vs pT) is a ratio record holding
the values, linked to side records with `experimental_values: false`
(they compute and load none), public only as link targets.
`tests/test_public_records.py` enforces this; it is the practical test of a
fully vetted record.  Everything else lives in a separate collection with
the same layout (data/<type>/, records carry `staging_reason`), used through
`--extra-records`, and moves here once it is vetted and computable:
- observable types without a computation;
- minimum-bias or p+p records (the pipeline needs centrality classes);
- PHOBOS ASCII tables until converted to a `value_table`;
- preliminary results (`status: preliminary`, with `source`; values in a
  `value_table`).  A result shown only as a ratio (STAR's preliminary Ru/Zr
  <pT>) is a ratio record holding the values, linked to side records with
  `experimental_values: false` (they compute and load none);
  compute_ratios computes preliminary ratio records only with
  --include-preliminary, which it passes to the side runs.

Out-of-scope observables (jets, heavy flavor, electromagnetic probes) are
not curated here.

Fields that change dispatch:
- `efficiency_corrected: false`: a detector-level quantity (uncorrected
  track counts), refused.  A ratio of two such quantities is computed as the
  ratio of corrected ones only if it declares `efficiency_cancels: true`.
- `flow_reference.plane: spectator`: flow relative to the spectator plane
  (ZDC/SMD), refused, because models have no spectators.
- Directed flow (`harmonic: 1`): rapidity-odd v1 needs `flow_reference.odd`
  (an eta-odd reference) and `sign_convention`: computed by
  `v1_odd_sp_diff_eta` (3D only), the POI the record's species (eta bins,
  or y bins of an identified species, its mass mapping each pT cell;
  `selects_species`), the reference charged hadrons.  The sign window
  names its own `species` and `pT` (default the record's) and an eta or
  y window: STAR's convention (nucleons positive near beam rapidity) has
  no counterpart without spectators, so its BES records anchor on pions,
  v1 < 0 at 0 < y < 1 (every energy and centrality in 1277069, >= 5
  sigma).  A y-binned POI honours an eta window (STAR TPC tracks, |eta|
  < 1) and `kinematic_range.p` (|p| < 1.6 GeV/c, STAR's PID limit; each
  cell weighted by its fraction inside; refused for other observables).
  POI cells count with their overlap share (eta and y bins; the reference
  keeps whole cells): until November 2026 an eta bin took whole cells by
  its snapped edges, and a bin narrower than a cell (STAR's EPD rings on
  0.1 cells) came out empty or doubled.
  Until November 2026 charged hadrons in eta bins only, every sum from the
  record's species grid; tests/test_toy_mc_v1_odd_pid.py (K+, pi, p
  v1(y) against particle level, counts per y bin within 0.5% with the
  cuts).  Rapidity-even v1 declares `v1_even`
  (`fit: factorization`): the experiments fit v11(pTa, pTb) = v1(pTa)
  v1(pTb) - K pTa pTb, K from global momentum conservation, which the
  models lack, so the model's pair matrix (distinct pairs; on 3D only pairs
  beyond the record's `eta_gap`, `pair_gap_fractions`) is factorized without K
  (`v1_even_factorization`, analysis/v1_even.py: pair-weighted rank-1 fit
  on `fit_pT_bins`, default the record's bins, other bins projected on
  it).  The sign is open: `sign_convention` {pT window, sign}, or
  `absolute: true` for a tabulated |v1|.  vs centrality or pT, 2D and 3D.
  A bin in which no event holds two particles (pT > 5 GeV in a hydro event)
  has no pairs of its own, only the rounding residue of m^2 - sum w^2:
  `v1_even.drop_rounding` zeroes it, the bin leaves the fit and its v1 comes
  from its pairs with the other bins.  Until December 2026 residue over
  residue (~1e8) entered the fit and could take a whole class with it (row
  1 of the Pb-Pb EoS + structure campaign, 2.76 TeV: three classes of six
  at v1 = 0 but for one bin at -1e4); classes without such a bin are
  unchanged.  tests/test_toy_mc_v1_even.py.  Otherwise refused: the even-harmonic
  machinery would return ~0.
- Flow relative to a lower-order plane (`method: event_plane` with
  `flow_reference.harmonic` m != harmonic n, m dividing n; key
  `vn_mixed_plane`, analysis/mixed_plane.py): STAR's v2 relative to the
  first-order EPD plane at 3-4.5 GeV (2907591).  The scalar-product analog
  of the event-plane result at low resolution, <Re q_n D_A*> /
  sqrt(<D_A D_B*><D_A D_C*>/<D_B D_C*>), D_X the distinct (n/m)-tuples of
  subevent X at harmonic m (A: `flow_reference.eta`/`pT`; B, C:
  `flow_reference.resolution_subevents`); tuple-count event weights; the
  sign of Psi_m drops out for even n/m.  3D containers only (2D refused:
  no longitudinal structure); the POI (species grid, y or eta window,
  _poi_cell_weights) must not share particles with A (refused).
  Fixed-target windows are curated in the centre-of-mass frame (eta_lab -
  y_beam).  ToyGenConfig.plane_lock correlates Psi_n with Psi_m;
  tests/test_toy_mc_mixed_plane.py (v2 <cos 2(Psi_2 - Psi_1)> recovered,
  zero for independent planes).
- Side-dependent references and decorrelation (analysis/eta_regions.py;
  ALICE 2679248): a cumulant_order-2 v_n(eta) whose
  `flow_reference.segments` carry a `partner` region (key
  vn2_eta_partner): each bin correlated with the reference of its side,
  divided by sqrt(<<cos n(phi^X - phi^Y)>>), the reference with its partner
  (not |Q_Y|^2, which ignores the decorrelation between the two).
  `correlation_type: longitudinal_decorrelation` with `quantity: r_nn`
  (key rnn_decorrelation): r_{n|n}(eta) = opposite- over same-side
  correlation with `decorrelation_reference` at +-|eta_ref|, both
  orientations pooled.  Distinct particles, pair-count event weights.
  Both r_{n|n} and T_n (below) need 3D containers and are refused on 2D: a
  boost-invariant container gives r = 1 and T_n = 0 identically, a
  constant with zero error that is no model result (until November 2026
  computed; ALICE 2679248 on the Pb-Pb 5.02 lattice point).  `quantity: T_n` (key tn_four_plane; STAR 2928639's
  four-plane correlator, particle level, Eqs. 17-19): T_n{ba; dc} =
  <<sin n(phi_b - Psi_a) sin n(Psi_d - phi_c)>> / (<cos n(phi_b -
  Psi_a)><cos n(Psi_d - phi_c)>), b, c the record's |eta| window at -/+,
  a, d the decorrelation_reference at -/+|eta_ref|; the scalar-product
  analog (each e^{i n Psi} the window's flow vector: the event-plane result
  at low resolution of a and d, whose normalization cancels), tuple-count
  event weights, mirror-symmetric, zero without decorrelation.
  ToyGenConfig.plane_eta_twist turns Psi_n with eta;
  tests/test_toy_mc_eta_regions.py (3D: both equal the correlators of the
  generated flow vectors, r falls with |eta|; T_2 equals the explicit
  quadruplet and pair sums and is positive for a twist; r = 1, T_2 = 0
  without the twist; v = sqrt(<v^2>) without it, 2D and 3D; r and T
  refused on 2D).
- Three sets of two-particle correlations (`method: three_subevent_2pc`,
  key vn_3x2pc, analysis/three_sub_2pc.py; ALICE 2848254, PHENIX's 3x2PC):
  v_n(POI) = sqrt(c(POI, B) c(POI, C) / c(B, C)), the reference regions in
  `flow_reference.subevents` B, C; distinct pairs, pair-count event
  weights; the POI the record's species in an eta or y window (2D: the
  species axis; 3D: the species grid, a POI that may share particles with
  B or C refused).  The experiments' non-flow removal (template fits)
  leaves the flow a model without non-flow computes.  analysis/frames.py
  maps flow_reference.subevents (and resolution_subevents) with the
  record; tests/test_toy_mc_3x2pc.py (the generated v2(pT), 2D and 3D, eta
  and y windows; the frame flip).
- Pairs in bins of their pseudorapidity difference (`dimensionality:
  differential_delta_eta`, `kinematic_range.delta_eta` bins of |Delta eta|;
  key vn2_pair_deta; STAR's v_3^2{2}(Delta eta), 1414638): <cos n(phi_1 -
  phi_2)> over the distinct charged pairs of the record's eta and pT window
  in each bin, events weighted by their pairs, stated as the signed square
  (`cumulant_combination` {kind: square, orders: [2]}; the integrated
  v_n^2{2} records of the paper are ordinary square combinations).  3D: the
  pairs of eta cells i, j weighted by the fraction of their particle pairs
  in the bin (`QGridData.pair_deta_fractions`, uniform within cells, so
  structure finer than a cell is not resolved); 2D: every bin the window's
  c_n{2} (boost invariance, as a pair gap on 2D).  Subevents, gaps,
  identified species and bins beyond the window's extent are refused.
  tests/test_toy_mc_pair_deta.py (the fractions against Monte Carlo pairs;
  bins tiling [0, 2] sum to the window's c_n{2} exactly; a plane turning
  with eta, ToyGenConfig.plane_eta_twist, against particle-level pairs per
  bin; 2D flat).
- `value_scale` with Glauber normalizations: a table of dN/dy / (0.5
  <N_part>) (STAR 1510593) is one record per class with value_scale =
  2/<N_part> of its own axis, as ATLAS's spectra over <T_AA> (the errors
  exclude the N_part uncertainty).  HEPData's descriptions can name the
  plotted normalization while the table holds the unnormalized values
  (STAR 1748776's Fig. 9 = Table IV's dN/dy): check the values against the
  paper.
- `kinematic_range.y.mass`: a rapidity window with one assumed mass (PHOBOS
  and ATLAS y_pi): spectra, yields (a window, or per y bin) and <pT>.
- Per-bin yields and <pT>: eta bins (`dimensionality: differential_eta`)
  or y bins (`differential_y`; per-bin yields need no dimensionality),
  all bins of a record in one pass (`pipeline_dispatch._linear_sums_2d` /
  `_linear_sums_3d`: the per-particle weights of every bin, one matrix
  product; a pT cell the window cuts: below).  Per-bin yields compute on 2D too (until November 2026: 3D
  only); <pT> per bin until then returned the integrated value under
  per-bin labels.  A bin without particles gives NaN;
  tests/test_toy_mc_bins_ypi.py.
- `method: event_plane` or `scalar_product` with `particles: AB` (STAR's
  eta-sub event plane: the particle in one TPC half, the plane from the
  other; ALICE's two-subevent scalar product): the
  two-subevent correlation below, the event-plane result at low
  resolution.
- Two-subevent v_n{2} (`particles: AB`) of an identified species: computed
  by `vn2_gap_poi`, the particle of interest (record species, top-level
  pT) in one subevent with the reference (`subevents.<X>.particle_id`,
  default charged) in the other, over the reference v_n{2}ab.  A pT bin
  without POI pairs gives NaN (until November 2026: 0).  Its 3D
  prepare receives the unselected container (`selects_species`,
  `pipeline_dispatch.container_for_prepare`).
- `observable_type: radial_flow` (`analysis/radial_flow.py`, key
  `radial_flow`): `quantity` v0 | v0_pT | normalized_covariance |
  v0_pT_over_v0, two subevents (`particles: AB`, `subevents.{A,B}`
  eta windows), `reference_pT` (the [pT] range), kinematic_range.pT (the
  range normalizing n(pT), plus the pT bins), optional
  `multiplicity_baseline` (deviations at fixed multiplicity, the
  counterpart of narrow N_ch bins: per-class linear regression).  Pairs of
  a particle with itself are removed exactly from per-cell sums of
  w_a w_b (1, pT, pT^2): they matter on 2D containers, where both windows
  hold every particle.  One value per pT bin (`SINGLE_ROW_KEYS`);
  tests/test_toy_mc_radial_flow.py.
- `value_scale`: a factor the tabulated values carry (1000 for "x 10^3");
  load_experimental divides by it.
- `particle_spectra` `value_type`: `invariant_yield` (1/(2 pi pT)
  d2N/(dpT dy)) or `dN_dpT_dy` (d2N/(dpT dy), ALICE 1759506); anything
  else is refused.  audit_metadata checks it against the header.
- `errors_excluded`: error labels load_experimental does not add: contained
  in another component (ALICE 'syst. uncorr.' inside 'syst.'), or not
  carried by the record's quantity (ATLAS 2601282 'syst, TAA': spectra
  tabulated over <T_AA>, multiplied back by value_scale = 1/<T_AA> into
  per-event yields, which have no <T_AA> uncertainty); '<label>#<k>' names
  the k-th component of that label (ALICE 1244523: 'sys' twice, the total
  and its multiplicity-uncorrelated part, 'sys#2').
- `table_rows`: the table rows a record holds (ascending).  For tables
  whose rows overlap as classes (0-1% and 0-5% in one ATLAS table), one
  record per non-overlapping set; the loader and the audits honour it.
- `centrality.points` + `point_window`: a table that gives one centrality
  value per point and no class edges; the classes are the windows around
  the points (validate.py checks this).
- A `particle_id.species` the simulations cannot provide (heavy flavour,
  quarkonia, leptons, photons, eta, resonances such as Sigma(1385), ...)
  is refused (`analysis.species.species_known`) instead of computing zero.
  pi0 and K0_S come from isospin, (pi+ + pi-)/2 and (K+ + K-)/2, unless
  the container has an explicit 111 / 310 axis (`species._ISOSPIN`).
  A species the container lacks (phi, Omega, Lambda on 2D JETSCAPE; any
  identified species on a 3D grid without species grids) is skipped by
  run_pipeline and the toy harness (`species.species_unavailable`):
  until November 2026 it computed zero, or (3D) charged hadrons, and
  'Lambda' read the proton axis x 2.
- `particle_id.charge_average`: the measurement is (h+ + h-)/2 (or
  (pi+ + pi-)/2, ...); absolute quantities are half of the sum.
- Ratio records link `numerator_record` / `denominator_record` (path, with
  `#<doc>` for multi-document files); `tests/test_ratio_links.py` checks every link
  against `numerator_system` / `denominator_system` (the nuclei, and the energy
  when the side names one: energy ratios, `ratio_type: energy_ratio`, 'Pb+Pb
  5.02 TeV' over 'Pb+Pb 2.76 TeV', the two sides on two packages).  Each side
  is computed at the ratio's centrality classes (`ratios.at_ratio_classes`:
  ALICE's ratio tables are binned otherwise than its v_n tables; table_rows
  dropped, a point-valued side refused, combined_from must tile) and, when
  differential, in the ratio's bins (`at_ratio_bins`: binning keys replaced,
  the side's min/max kept, since they may set the reference); compute_ratios
  aligns the ratio's points per class and bin (spectra and per-eta yields,
  which carry no `dimensionality`, count as differential: the dispatcher's
  `extract_differential_bins`).  Ratios within one system
  (`ratio_type: centrality_ratio`, each class over `denominator_class`;
  `rapidity_ratio`, two windows at one class; ATLAS 3170344) run on one set,
  once, every replicate paired with itself; `side_normalization` {pT: {min,
  max}} divides each spectrum side by its yield over that range in every
  replicate (`ratios.side_normalized`; weights (hi^2 - lo^2)/2, exact for
  the pipeline's invariant yield; a bin across a limit is refused).  ATLAS's
  normalization is the fiducial 0.27-5 GeV yield although its bins start at
  0.21 GeV (its ratio tables reproduced to 0.1%);
  tests/test_ratios.py.  Particle ratios within one system link two
  species' records the same way (ALICE 1244523 K/pi, p/pi vs pT and
  integrated); a ratio's `scale` multiplies it (Lambda/K0S =
  (Lambda + Lambdabar) / (2 K0S): 0.5).  `ratio_type: system_combination`
  (`combination: mean`) is no ratio: one observable over two systems
  combined (STAR's "Ru+Ru and Zr+Zr combined": 2928639's T_n and r_n), the
  mean of its two linked records, each on its own system's simulation set,
  in the same joint jackknife (`joint_jackknife(..., mean=)`); its values
  in the record, the per-system sides value-less when not published
  (`experimental_values: false`).  The mean stands for the pooled events of
  two samples of about equal size (to second order in the systems'
  difference for a ratio of correlators); tests/test_ratios.py.
- Flow-[pT] correlations (`observable_type: flow_pT_correlations`, key
  `rho_vn2_pT`, analysis/flow_pt.py): value_type `rho_n`, rho(v_n^2,
  [pT]) = cov_n / sqrt(var(v_n^2) c_k), `cov_n` (GeV), or
  `cov_n_over_pT` (cov_n / <[pT]>, the class mean of the pT window,
  triplet-weighted as in cov_n).  The record
  states each term's windows: `covariance_method` standard | two_subevent
  (flow pair from A and C, the pT particle from A or C) | three_subevent
  (pT particle from B) | combined_subevent (the mean of two and three);
  `variance_terms` {c4, c2}: standard (the full window) or two_subevent
  (A|C), var = c_n{4} + c_n{2}^2; `ck_window` full | A | B | C;
  subevents A, B, C (`particles: ABC`).  ALICE 1966120: three subevents,
  var and c_k from subevents; ATLAS 2075412: c4 standard, c2 two-subevent,
  c_k full, narrow Sigma E_T bins (`multiplicity_baseline`: [pT] in cov and
  c_k, and the v_n^2 terms of var, at fixed multiplicity).  Every term is a
  sum over distinct particles: set-partition inclusion-exclusion with one
  window, harmonic and pT power per member (`flow_pt.CellSums`, weights a
  window share times 1/nsamples per particle), so coincidences vanish for
  disjoint 3D windows and are removed exactly on 2D; the pT-weighted flow
  vector of a coincidence term is the cell's flow vector times its mean
  pT.  Signed root of var x c_k.  tests/test_toy_mc_flow_pt.py: three-
  subevent cov exact against explicit particle triplets (others within
  0.1%), the injected rho on 2D and 3D, zero without it, oversampled
  events, the baseline.  ATLAS's points carry no class edges: classes run
  midway between the tabulated mean centralities.  STAR 2937844:
  `variance_terms.c4: none` gives rho_n = cov_n / (<v_n^2>
  sqrt(<(dpT)^2>)) (Eq. 6), and `ck_window: two_subevent` the pairs of c_k
  across A and C (deviations from the full window's mean pT);
  tests/test_toy_mc_flow_pt.py (both equal the separately computed terms
  on 3D).  rho(v_m^2, v_n^2, [pT]) (ALICE Table 4) is not computed.
- Multi-particle cumulants with ATLAS's methods (`cumulant_method:
  standard | three_subevent`, key `multi_cumulant`,
  analysis/multi_cumulants.py; ATLAS 1728935, JHEP 01 (2020) 051):
  flow_vn records (harmonic n, cumulant_order 4 or 6, `cumulant_quantity`
  cumulant | normalized | coefficient | ratio with `ratio_order`: c_n{2k},
  nc_n{4} = c_n{4}/c_n{2}^2, nc_n{6} = c_n{6}/(4 c_n{2}^3), v_n{2k},
  v_n{4}/v_n{2}, v_n{6}/v_n{4}) and flow_harmonic_correlations
  (symmetric_cumulant [n, m]: sc, nsc; asymmetric_cumulant [n]: ac_n{3} =
  <<e^{i(n phi1 + n phi2 - 2n phi3)}>>, nac = ac / sqrt((2 c_n{2}^2 +
  c_n{4}) c_2n{2})).  Standard: every particle in kinematic_range;
  three-subevent (particles AABC, or ABC for ac): subevents A, B, C, each
  cumulant the mean of the three measurements with the subevents
  interchanged (c_n{4} = <<4>>_{2X|Y,Z} - 2 <<2>>_{X|Y} <<2>>_{X|Z}).
  Every two-particle cumulant of a normalization or a ratio is c_n{2}
  between `normalization_subevents` A and C (default: the three-subevent
  record's A, C).  `multiplicity_baseline` {eta, pT}: ATLAS forms each
  cumulant in narrow reference event classes (Sigma E_T, 0.002 TeV; or
  N_ch^rec, unit bins) and combines them with the numbers of events; the
  pipeline takes each correlator's average at the event's multiplicity
  along a weighted linear regression within the class, forms the cumulant
  per event and averages it over the class's events (exact for narrow
  intervals when the interval averages are linear in the multiplicity;
  model intervals would hold a few events each), and normalizations and
  ratios from the combined cumulants, as the paper.  Sums over distinct
  particles (flow_pt.CellSums), tuple-count event weights; Q_{n+m} (sc)
  and Q_{2n} (ac) required, harmonics only in coincidence terms dropped
  with a note; harmonic 1 refused.  value_type 'v_2{4} / v_2{2}' is not
  refused as a ratio of coefficients for these records.
  tests/test_toy_mc_multi_cumulants.py (3D exact against closed-form
  Q-vector sums for c_2{4}, sc, ac of both methods; v_2{6} and sc equal
  to vn6_single and sc_mn; nc_2{4}, nc_2{6}, ratios, nsc, nac of a
  Bessel-Gaussian toy on 2D and 3D; the regression exact against explicit
  intervals and recovering the fixed-multiplicity nc_2{4} of a toy whose
  <v_2^2> rises with multiplicity).  The paper's Sigma E_T and N_ch^rec
  axes: classes from the published distributions
  (scripts/curate_atlas_cumulants_pbpb_5020.py: grid intervals checked
  against the tabulated means, percentile scales from the paper's own
  v_n{2} tables, the knee and trigger anchors reproduced).
- Symmetric cumulants (`correlation_type: symmetric_cumulant`, key
  `sc_mn`): two harmonics only, and `normalized` is required (true: NSC =
  SC / (<v_m^2><v_n^2>)); `normalization_eta_gap` takes the denominator
  from the two halves of the window separated by the gap (ALICE, STAR:
  |Delta eta| > 1).  With `particles: AB` (subevents A, B; ALICE 2825785's
  |Delta eta| > 0.8 on the multiparticle correlations) every term is
  across the subevents: <<m, n | -m, -n>> with m, n in one and -m, -n in
  the other, <<m | -m>>, <<n | -n>>, both orientations pooled
  (`_sc_sub_data`, flow_pt.distinct); a normalization gap is then
  refused.  Three harmonics (ALICE 1839720): SC(k, l, m) = <<k,l,m,-k,-l,-m>>
  - <<k,l,-k,-l>><<m,-m>> - ... + 2<<k,-k>><<l,-l>><<m,-m>> (Eq. 5) in one
  window (`_sc3_data`: distinct_gf for the six-particle term), NSC over
  <<k,-k>><<l,-l>><<m,-m>>; refused unless the container stores harmonics
  up to k+l+m (the coincidence terms of a small difference, as SC(m, n)
  needs Q_{m+n}).  More harmonics are refused.
- Linear and mode-coupled flow harmonics (`correlation_type:
  mode_coupling`, key `mode_coupling`, analysis/mode_coupling.py):
  harmonics [k, n, m] with k = n + m, or [k, n, m, l] with k = n + m + l
  (v_{6,222}, v_{7,223}), `quantity` C | v_inclusive | v_mode_coupled |
  v_linear | chi | rho, from P2 = <<cos k(phi1 - phi2)>>, C = <<cos(k
  phi1 - n phi2 - m phi3 [- l phi4])>> and <v_n^2 v_m^2 [v_l^2]> = <<cos(n
  phi1 + m phi2 [+ l phi3] - n phi4 - m phi5 [- l phi6])>> over distinct
  particles (flow_pt.CellSums: set partitions to four members, the
  generating function distinct_gf beyond), in one window or with two
  subevents (`particles: AB`: particle 1 of P2 and C in one subevent, the
  first half of the normalization; both orientations pooled, where ALICE
  averages the two subevents' ratios); `chi_denominator: factorized`
  divides by sqrt(<v_n^2><v_m^2>) (STAR's differential chi_{5,23}).
  differential_pT: particle 1 in the bin, normalizations over the record's
  pT.  One value per bin (`SINGLE_ROW_KEYS`); signed roots; a harmonic the
  container does not store is refused.  The split layout
  (`flow_reference.subevents` A, B; CMS 1759853): particle 1 in the
  record's window (the tracker, each pT bin), the first lower harmonic in
  A and the rest in B (Re<Q_k Q_nA* Q_mB*>), the normalization's positive
  harmonics in A, both orientations pooled; quantities C, v_mode_coupled
  (v_k{Psi_nm}) and chi with `chi_denominator: poi` (C over Re<Q_n Q_m
  Q_nA* Q_mB*>, the tracker Q_n Q_m in the same pT bin).  STAR 1802752,
  2634985; ALICE 1599396, 1778342 (ALICE's chi_{6,24}, Eq. A.4 of JHEP 05
  (2020) 085, is not computed); CMS 1759853;
  tests/test_toy_mc_mode_coupling.py (C equal to explicit triplet and
  quadruplet sums on 3D, and the split layout's C, normalization and chi
  denominator; the injected chi_{4,22}, chi_{5,23}, chi_{6,222},
  chi_{7,223} recovered on 2D and 3D, ToyGenConfig.nonlinear).
- Symmetry-plane correlations (`correlation_type: plane_correlation`, key
  `plane_corr_sp`, analysis/plane_correlations.py): <cos(sum c_i n_i
  Phi_{n_i})>, `planes` [{harmonic, coefficient}] (two or three, sum c n =
  0), each plane from its own subevent (`plane_subevents`: P, N or A, B, C,
  lists of eta ranges), the scalar-product method (`estimator: SP`; EP
  depends on the detector's event-plane resolution, refused): <Re prod
  q_n^c> over the resolutions sqrt(<q_X^c q_Y^c*>), three subevents for
  the plane in B, ATLAS's assignments and types averaged.  Each q^c is a
  sum over distinct c-tuples of the subevent per event over their number
  (any number of members: the generating function `distinct_gf`), events
  weighted equally.  ATLAS 1283339 (the E_T-weighted calorimeter flow
  vectors from charged particles with unit weights).  The Gaussian
  Estimator (`estimator: GE`, key plane_corr_ge; ALICE 2628969, 2825788):
  one window (the record's kinematic_range), any number of planes,
  sqrt(pi/4) N / sqrt(D) with N = <<e^{i sum sign(c) n phi}>> over sum |c|
  distinct particles (prod v^|c| cos(...)) and D = <prod v_n^{2|c|}> over
  twice as many (up to twelve: distinct_gf), tuple-count event weights,
  signed root of D; the prepares keep only the window's cells (hundreds of
  power sums).  tests/test_toy_mc_plane_correlations.py (distinct_gf
  against explicit tuples to six members; SP: the generated correlations
  on 2D and 3D; GE: explicit tuple sums on 3D, the GE of the generated
  flow, to twelve particles, on 2D and 3D).
- pT-dependent flow-vector fluctuations (`correlation_type:
  pT_flow_vector_fluctuations`, key `flow_vector_fluct`,
  analysis/flow_vector_fluct.py; ALICE 2771093): one harmonic, POI pT
  bins, reference particles from `flow_reference.pT`; `quantity` v_ratio
  (v_n{2}/v_n[2]) | r (r_n(pT^a, `trigger_pT`)) | A_f | M_f |
  angle_lower_limit | magnitude_upper_limit.  Two-particle correlators
  across `subevents` A, B (`particles: AB`; ALICE's |Delta eta| >= 0.8 as
  -0.8 < eta < -0.4 and 0.4 < eta < 0.8), four-particle ones with the
  positive harmonics in one of `four_particle_subevents` and the negative
  in the other; both orientations pooled, distinct particles
  (flow_pt.CellSums), tuple-count event weights.  ToyGenConfig.plane_twist
  turns the flow angle with pT; tests/test_toy_mc_flow_vector_fluct.py
  (3D: the measured ratios equal the correlators of the generated flow
  vectors and fall below 1; all 1 without the twist, 2D and 3D).
- Asymmetric systems (p+Pb, d+Au, 3He+Au, Cu+Au): `collision_system.frame`
  (lab | nn_cms), `rapidity_shift` (y_lab = y_cms + shift; ALICE p-Pb
  -0.465) and `forward_beam` (the beam toward +eta) state the frame of
  every eta/y window, the estimator's included.  2D containers are
  boost-invariant and frame-independent.  On 3D containers
  `analysis/frames.py` maps the windows into the container frame
  (nn_cms, `forward_beam` from `sim_frames` in config/sim_paths.yaml or
  the package's system entry): eta_c = +-(eta - shift), bins keep their
  row order; mirrored/segmented references are refused, and a container
  without a declared frame skips the record.  JETSCAPE 3D p+Pb and d+Au
  put the light projectile at +eta (tests/test_frames.py).
- `centrality.estimator.observable: spectator_neutrons` (ALICE ZNA): refused,
  models have no spectators.
- Centrality labels that are not percentile bins (a lone `MB` too: minimum
  bias is no class of the model's events) are refused
  (`centrality_classes_suspicious`); a record without
  `collision_system.energy_gev` matches no simulation group and is not
  public (`test_public_records`).
- `centrality.actual_classes` (per-system actual ranges of the nominal
  labels) assign the model classes; `centrality.normalization`
  {estimator_threshold, fraction_above, efficiency} replaces the group's
  sigma_inel anchor for that record: f = fraction_above / <P(Ntrk >=
  threshold)>, Ntrk = Poisson(efficiency x N) in the estimator acceptance
  (`weights.threshold_anchor`, run_pipeline `_record_anchor`).  f > 1 (a
  low-multiplicity model) is kept: its most peripheral events fall beyond
  100%; the record's own anchor is written as record_* attrs.  STAR
  isobars (1914564, 2822399): Table III ranges, F50 = 0.4712 (Ru), 0.4590
  (Zr), efficiency 0.87 (scripts/curate_star_isobar_centrality.py).
- `centrality.estimator.sum: transverse_mass` (optional `mass`, default
  the pion's): the estimator sums sqrt(pT^2 + mass^2) over the charged
  particles in its acceptance instead of counting them (ALICE 2933773's
  TPC E_T; `pipeline_dispatch.estimator_transverse_mass`, a cell's m_T at
  its mean pT when the container stores sum_pt, else at its mean pT^2).
  Ranking follows E_T; the variable is E_T / m~, m~ = sum m_T^2 / sum m_T
  over the sample, so the Poisson weights smear it with E_T's
  compound-Poisson width.  `observable: ET` alone (ATLAS FCal, CMS HF)
  still means the charged count; classes in track count refuse it.
  tests/test_centrality_et_estimator.py (the sums against the particles,
  2D and 3D; E_T classes select a higher <pT> than N_ch classes in the
  same window, ALICE's energy bias).
- `centrality.percentiles: true`: the classes are percentile intervals
  although they look like kinematic bins to `centrality_classes_suspicious`
  (non-integer edges within the top few percent: ALICE's 0-0.005% ...
  4.5-5%, ATLAS's narrow Sigma E_T intervals); parsing, range and overlap
  are still checked.
- `centrality.estimator.efficiency`: percentile classes of a count of
  reconstructed tracks (ATLAS's N_ch^rec, 0.6): the model's count is
  Poisson(efficiency x N) in the estimator acceptance (run_pipeline
  `_record_anchor`, the toy harness likewise); default the run's
  `--poisson-efficiency`.
- Higher moments of the event-by-event mean pT (`observable_type:
  mean_pT_fluctuations` with `pT_moment`: c2 | c3 | c4 | k2 | k3 | gamma |
  Gamma | kappa, key `pT_moments`, analysis/pt_moments.py; ATLAS 2806288,
  ALICE 2933773): per event the distinct-tuple sums of (p_i - M) with the
  particles' window weights, from the power sums sum a^m p^j (j <= m <=
  4) by set partitions; the class values <c_n> with tuple-count event
  weights, M the class mean <[pT]> (with `multiplicity_baseline`: the
  mean at the event's multiplicity, ATLAS's unit N_ch^rec intervals).  k2,
  k3 over M^n (ATLAS) or, `moment_normalization: moment`, over <[pT]^(n)>
  (ALICE); gamma = c3/c2^(3/2), Gamma = c3 M/c2^2, kappa = c4/c2^2 (the
  central fourth moment: ALICE's (c4 + 3 c2^2)/c2^2).  A cell's third and
  fourth powers of pT from its mean and variance (sum_pt, sum_pt2; cell
  centres where not stored), entering coincidence terms only.
  tests/test_toy_mc_pt_moments.py (exact against explicit tuples; k2, k3,
  gamma, Gamma, kappa of a toy with a skewed event temperature, 2D and 3D;
  the baseline at fixed multiplicity).
- `centrality.multiplicity_bins.normalized_to` {percentile}: classes in
  units of the estimator count R above which that percentile of the cross
  section lies (ATLAS 2806288's N_ch / N_ch^{5%}): lo <= N_trk / R < hi,
  N_trk = Poisson(efficiency x N); R from the events' own distribution
  with the group's anchor and importance weights, rebuilt in each
  jackknife replicate (`weights.NormalizedMultiplicityBinWeights`);
  tests/test_normalized_multiplicity_bins.py.  ATLAS's N_ch^{5%} is the
  count above which 5.063% (Pb+Pb) or 5.099% (Xe+Xe) of the cross section
  lies: its distribution (Suppl. Fig. 3, arbitrary normalization) against
  the FCal centrality at fixed N_ch (Aux. Fig. 2b), which equals the N_ch
  percentile where the distribution is flat in centrality
  (scripts/curate_atlas_pt_moments_ucc_5tev.py; 5.0 until November 2026).
- `centrality.abscissa_bins` {eta, pT, reference_class}: classes of the
  estimator labelled on another count's scale (CMS 2747107: 50 GeV
  intervals of HF E_T reported at N_ch / N_ch^0 of |eta| < 0.5): a class
  'lo-hi' holds the events whose estimator lies between the values where
  the conditional mean of the abscissa count (binned over estimator
  quantiles, made monotone) over its mean in the reference percentile
  class equals lo and hi -- intervals of the estimator, as the
  experiment's; scale and reference rebuilt per replicate
  (`weights.AbscissaBinWeights`; run_pipeline `_abscissa_counts`, the toy
  harness likewise).  A ratio's denominator side at its reference class
  is an ordinary percentile record.  The estimator may sum transverse mass
  (ALICE's TPC E_T).  tests/test_abscissa_bins.py.  Where the experiment
  tabulates each interval's mean abscissa and event fraction but not its
  edges (ALICE 2933773 Fig. 3, CMS 2747107 Fig. 2), the edges are solved
  from them (`analysis/interval_edges.py`: the density exponential within
  each interval, the means matched within 2e-4 with smooth widths;
  midpoints between the means sit up to 0.06 of a width low in a steep
  tail, the fractions there several percent high);
  tests/test_interval_edges.py.
- Multiplicity distributions in classes (`observable_type:
  multiplicity_distribution`, `value_type: event_fraction`,
  `normalization: cross_section`; key `event_fraction`): the fraction of
  the cross section in each class -- the class's events (importance
  weights included) over the record's anchor total, a replicate's total
  the share of the events it keeps (run_pipeline and the toy harness pass
  n_ref per simulated event as the param `anchor_nref_per_event`).  ALICE
  2933773 Fig. 3 and CMS 2747107 Fig. 2 on the abscissa scale, ATLAS
  2806288 Suppl. Fig. 3 in units of N_ch^{5%} (its arbitrary normalization
  fixed by Aux. Fig. 2b: `value_scale`).  A distribution normalized to its
  own classes (CMS: the 44 intervals, summing to 0.99112) is a
  centrality_ratio record over the classes' union with that `scale`.
  Classes in absolute track count and threshold normalizations are
  refused (no cross-section total); other multiplicity_distribution
  records (detector-level P(N_trk)) are not dispatched.  Percentile
  classes hold their width exactly (zero jackknife error).
  tests/test_event_fraction.py.
- Identical-pion femtoscopy (`observable_type: femtoscopy`, key
  `femtoscopy`, analysis/hbt.py): from per-event HBT pair sums (the 2D
  container's optional `hbt`, the iEBE-MUSIC standard output's section 9:
  per row of like-sign species, single-particle K_T bin = pair K_T in the
  smoothness approximation, lab azimuth bin and q point of the particle's
  own LCMS, num = sum_{i != j} cos(q.dx~), pairs = N (N - 1)), C - 1 =
  sum_ev (w / nsamples^2) sum_F num / the same of pairs per class and
  replicate, fitted at the stored q points with their d^3q weights over the
  record's |q| range (`fit`: gaussian_3d with the record's `cross_terms`,
  or levy_1d on the Lebedev average over directions), without Coulomb or a
  background.  Azimuth bins are summed as these real values, never by
  adding S across them (per-particle out/side; peripheral R_o, R_s 15-25%
  high otherwise).  `pair_kT` bins on the model's K_T edges are summed;
  others, and points, interpolated linearly in m_T between the bins'
  pair-weighted <K_T>.  `azimuthal` {harmonic 2 | 3, quantity R2 (angle
  bins) | R2_0 | R2_n | ratio, denominator, scale, lambda phi_average |
  free, plane}: each event's azimuth bins weighted by exp(-i m (Phi_F -
  Psi_n)), Psi_n from its charged flow vector in `plane`, m = n, 2n, 3n
  (the planes' randomness samples the relative angle beyond the 12 bins'
  Nyquist limit; a reconstruction with m = n alone left out the higher
  harmonics of C and biased the amplitudes 5-20% in the toy), corrected
  for the lab bin width by 1/sinc(m dPhi/2), C rebuilt at the angles and
  fitted, R^2_{mu,n} = <R^2_mu cos n phi> (sin for out_side).  lambda and
  R_inv are refused (the per-particle LCMS gives radii within 1-3% of
  exact pairs, lambda 1-8% high); kaons and protons are not curated
  (final-state models).  Fits are cached by the class's C(q), so the
  records of one table fit once per class and replicate; the per-event
  sums of a K_T unit are shared by the records that need them.  Records:
  scripts/curate_hbt_pion_radii.py (STAR 664843, 635102, 1286656; PHENIX
  642225, 1362210, 1279634, 1624209, 2806798; ALICE 881884, 1384807,
  1512303, 1664538; CMS 2670243), each fit range from the paper or, where
  not stated, the curation's choice in `fit.q_range_note`.  On 2D
  containers the sums cover one window |y| < y_cut whatever the record's
  (boost invariance).  3D containers carry them in bins of the pions'
  rapidity (`hbt.HBTSums3D`: the 2D block with `y_edges` and a y axis,
  each bin its own pairs as the K_T and azimuth bins are); a record's y
  window sums its bins and must lie on the edges (an eta window, or one
  off the edges, is refused on 3D), the plane comes from the charged grid
  and <pT> from the pion grids in the window.  R^2_ol (`R2_out_long`, with
  `cross_terms` out_long; Fourier cos n Phi, as o, s, l) is non-zero only
  away from mid-rapidity, so it needs 3D; a femtoscopy record's species
  are the sums', not the grids' (`species.record_species_unavailable`).
  Until December 2026 femtoscopy was 2D only.
  tests/test_toy_mc_hbt.py (a Gaussian source drawn per pion in its own
  LCMS: the radii in every K_T bin and class; azimuthal oscillations of
  R^2_side, R^2_out, R^2_os recovered from the container's own planes,
  times the plane resolution; merged bins, interpolation, m_T bins and
  points, a Levy C exact; the container block and refusals; 3D: a source
  whose R_long and out-long tilt change with y gives each window its own
  radii and R^2_ol (+, 0, - forward, mid, backward), the azimuthal radii
  from the 3D planes, <pT> from y-binned pion grids exactly).
- `centrality.slices` {within, eta, pT, efficiency}: slices of a second
  count within a percentile class of the estimator (ATLAS 2806288 Fig. 4
  and Aux. Fig. 4: N_ch slices of the FCal 0-1% and 0-0.5% events): a
  class 'lo-hi' holds the events of the `within` class whose N_trk =
  Poisson(efficiency x N) (charged particles in the slice windows)
  satisfies lo <= N_trk / <N_trk>_within < hi; an event's weight is its
  weight in the `within` class times the slice's probability; the class
  mean and the `within` class rebuilt per replicate
  (`weights.SliceWeights`; run_pipeline `_abscissa_counts`, the toy
  harness likewise).  Refused with multiplicity_bins, abscissa_bins and
  the percentile-only options.  tests/test_slice_classes.py.
- `averaging: events` (mean_pT, integrated): <[pT]>, the mean of the
  events' [pT] with the class weights (ATLAS's), instead of the pooled
  sum pT / sum N, which is higher by cov(N, [pT]) / <N> (FCal 0-1%: ~2e-4
  relative, the size of ATLAS's Fig. 4 errors at Delta = 0); per-bin <pT>
  refuses it.  tests/test_slice_classes.py.
- A ratio record's `offset` adds to scale x numerator / denominator
  (ATLAS's Delta pT / <[pT]>: the ratio minus 1); errors unchanged;
  tests/test_ratios.py.
- `centrality.multiplicity_bins` {efficiency}: the classes are ranges of
  the estimator's track count ('10-20', no '%': 10 <= N_trk < 20), not
  percentiles (STAR's isobar ratios vs N_trk(|eta| < 0.5), ATLAS N_ch^rec,
  CMS N_trk^offline).  A model event of charged multiplicity N in the
  estimator acceptance has N_trk = Poisson(efficiency x N) (cent method
  poisson; efficiency x N with simple) and enters each class with that
  probability (`weights.MultiplicityBinWeights`, chosen by
  `weights.estimator_weights`): a Ru and a Zr event of one N_trk share a
  class at different percentiles.  Absolute: no anchor, nothing
  re-estimated per jackknife replicate, and actual_classes,
  normalization, combined_from and points are refused.  N counts charged
  particles in the record's acceptance (3D: the charged selection, x2 on
  a positives-only grid; 2D: never a package's own `cent_mult`).  On 2D
  containers N is the event's expected count, so classes select on it
  without the binomial window noise of realized counts (toy: the top
  class's dN/deta 8% higher than with realized counts).
  `combined_from: unit_multiplicity` (STAR's isobar results: every
  observable in unit N_trk bins, averaged into the wider bins): each class
  from cells of one track, cell k each event with weight P(N_trk = k),
  every cell its own means (<<pT>>, a covariance's reference), averaged
  with the cells' expected events (`combination_weight`, default events;
  analysis/cent_combine.py `unit_cell_plan`), so the trivial dependence on
  N_trk across a class drops out (zr96c2 hydro: <v2^2 dpT> -1.6% at N_trk
  120-200).  Equal to the class value for a yield.  A cell under two
  expected events is left out (MIN_CELL_EVENTS: the cores' minimum), and a
  class of such cells only is NaN; with percentile classes the option is
  refused.  tests/test_toy_mc_multiplicity_bins.py (3D and 2D within 0.1%
  of explicit Poisson draws, run_pipeline = toy harness; cells: <dpT dpT>
  exact against particle sums per cell, below the whole class when <pT>
  rises with N).
- `efficiency_corrected: false` with `detector_efficiency` (yields,
  spectra) is computed as efficiency x N; without it, refused.
- `centrality.combined_from: unit_multiplicity`: class values combined
  from bins of one unit of the estimator multiplicity (STAR's
  centrality-bin-width correction); computed for classes in track count
  (`multiplicity_bins`, above), refused for percentile classes, since
  their cells would need the experiment's track counts at the edges.
- `centrality.combined_from: analysis_classes`: class values averaged from
  narrower percentile classes (`analysis_classes`, or
  `analysis_class_width`: ALICE 1%), weighted by `combination_weight`
  (yield of the record's species in its acceptance | charged_yield |
  events).  `analysis/cent_combine.py`: the observable is computed per
  sub-class and the values averaged, inside the jackknife; sub-classes
  must tile each class.  run_pipeline wraps the entry's core when tagging
  it (`_tag_entries`), the toy harness likewise;
  tests/test_toy_mc_cent_combine.py.
- A dependence on a lower pT cut (`p_T,min` axis, e.g. ALICE SC and v_n
  vs pT_min): one integrated record per point, pT [pT_min, max] and
  `table_rows: [j]`; audit_metadata checks the pairing.

## Pipeline

`resolve(record)` (in `analysis/dispatcher.py`) maps (method, cumulant
order, particles pattern, dimensionality) via `DISPATCH_TABLE`, or the
observable type via `DISPATCH_TABLE_BY_TYPE`, to a compute key.
`analysis/pipeline_dispatch.py:PIPELINE_DISPATCH[key]` provides:
- `prepare_data_2d` / `prepare_data_3d`, which cut the container with the
  record's acceptance;
- a `core_fn(data_dict, weights)` returning a flat array for one centrality
  class.

`run_pipeline.py` groups records by collision system, loads the container
once per group (the config key of a reaction string, 'AU AU', 'D AU',
'^3He Au', ...: `analysis.reactions.system_key`; a system without a
configured simulation is skipped, the Au+Au 200 GeV proxy only with
`--sim-proxy`; until November 2026 the proxy was the default and 'D AU'
records missed the configured d+Au simulation), builds the centrality weights, and runs one block
jackknife over all observables. It writes values, errors, the full
covariance (or, with `--covariance replicates`, the delete-one-block
replicates that give it exactly: `analysis.jackknife.covariance_from_replicates`;
6788 observables: 370 MB per run as a matrix, 1 MB as replicates), labels
and the experimental points (also aligned with the labels).

Records of one compute key that differ only in their centrality classes and
labels (one record per class of a table: 3414 of the 6020 dispatchable
public records reuse an earlier one's) share one prepared data dict
(`run_pipeline.prepare_key`: every measurement param but those in
`_PREPARE_KEY_SKIP`, which no prepare reads; a new param that a prepare
reads must stay out of that set), masked once per replicate
(`masked_entries`).  Cores must not modify their data dict.  Until November
2026 each record prepared and masked its own (ATLAS O+O, 8k synthetic
events: 49.8 s -> 19.1 s, 1 GB less held); tests/test_shared_prepares.py.  A
single run uses numpy's BLAS threads, which spin without gain on these sums
(the same O+O run: 2100% CPU, system time 4x user time; one thread,
`OPENBLAS_NUM_THREADS=1`, 16 s at 100%), and numpy madvises transparent huge
pages on large arrays: with THP defrag `madvise` and a full page cache every
page fault compacts memory directly (40k O+O: memory pressure 69.5% with 90
GB available, where systemd-oomd kills at 50%, taking tmux panes with it;
`NUMPY_MADVISE_HUGEPAGE=0`: 0.00, and 13.5 -> 6.5 min with the shared
prepares).  run_campaign sets both for its jobs; set them for single runs.

Fast sums (December 2026; tests/test_fast_sums.py pins each to the formula
it replaced).  A row of the Pb-Pb EoS + structure campaign (1389 events, 15
species, 70 pT cells) at 5.02 / 2.76 TeV: 28 / 30 min -> 5 / 4 min, and
11 / 6.5 -> 2.6 / 3.5 GB:
- `_make_jacobian_list` in closed form (the eta window's extent in true
  rapidity; by quadrature it was 69% of the run);
- a window's sums through `correlators.cell_sum` / `flow_vector_sum` (only
  the cells with weight, BLAS along pT), not `cut_qvectors`, which copies
  the whole container per window: use them in new 2D prepares;
- the reference's own sums once for all pT bins (`Container2D(...,
  ref_cache)`), an estimator's multiplicity once per group
  (`_charged_mult_2d`);
- per-class cores over all harmonics in one product (`_wmean`);
- no n_obs^2 covariance unless it is stored (`run_block_jackknife(...,
  covariance=False)` with `--covariance replicates`).
`analysis.jackknife.mask_data` masks per-event arrays in dicts, lists and
tuples, for run_pipeline and the toy harness alike (until December 2026
run_pipeline's own copy skipped arrays held in a list, and symmetry-plane
correlations crashed there although their toy tests passed).

Containers (`analysis/qvector.py`):
- **QVectorData (2D)**: `Qn[event, species, harmonic, pT]`, slot 0 the counts.
  It is flat in rapidity over |y| < `rap_max`. An η window is applied through
  the exact dy/dη Jacobian (`cutQn`). Nesting the cut gives the
  multi-weighted sums needed for self-correlation terms; `dQ0 = Σw²`.
  Because of boost invariance, gapped and ungapped v_n{2} differ only by
  self-correlations.
- **QGridData (3D)**: `Qn[event, η, pT, harmonic]` on a grid. Particles are
  unit-weighted, so `dQ0 = Q0`. Disjoint subevents have no self-correlation,
  so longitudinal decorrelation is visible. `MultiSpeciesGrid.select()`
  sums per-species grids.  A species grid may be binned in rapidity
  (`y_edges`, `y_mass`; O+O JETSCAPE-framework QnVector output):
  `QGridData.window_weights` maps eta windows per pT cell with the mass
  (fractional for yields, spectra, <pT>, E_T and POI sums via
  `poi_acceptance`; whole cells by mapped centre in `acceptance()` for
  unit-weight sums), `shared()` gives the expected POI-reference
  self-pairs, grids of different masses are not summed, and a y grid is
  never a reference (tests/test_toy_mc_rapidity_grid.py).  Qn may be
  complex64; window sums accumulate in double precision, from a lazily
  built summed-area table (`summed_area_tables`; ~2x the complex64 Qn in
  memory, keyed to the Qn object; tests/test_qgrid_window_sums.py).
- A 2D species axis with a PDG-0 row ("other charged", the iEBE-MUSIC
  standard output's) is an exact charged decomposition: 'charged' is every
  charged row (`species.exact_charged_rows`), else the legacy pi + K + p;
  K0_S = (K0 + K0bar)/2 from 311/-311 rows.  `species_nmax` (highest stored
  harmonic per row): a record's prepare gets Qn truncated to its species'
  (`pipeline_dispatch.container_for_prepare_2d`), so a harmonic Lambda or K0
  does not store is missing, never Q_n = 0.  tests/test_standard_species_axis.py.
- An optional `hbt` block on the 2D container (analysis.hbt.HBTSums):
  per-event HBT pair sums for femtoscopy records (above); saved and loaded
  with the container (until November 2026 `QVectorData.save` did not write
  `species_names` and `load` could not rebuild a container).
- **Simulation packages** (`analysis/sim_package.py`): `simulation.yaml` plus
  an external adapter returning the container arrays. `build_container`
  validates them. See docs/sim_interface.md §4.

Centrality (`analysis/weights.py`):
- simple percentiles, or Poisson-fluctuated weights, of the multiplicity in
  the record's estimator acceptance: the charged multiplicity in its eta
  and pT windows (2D: the Jacobian-weighted charged count, or a package's
  own `cent_mult`; 3D: `pipeline_dispatch.estimator_multiplicity_3d`, x2
  on a positives-only grid, a species collection's combined grid or its
  charged species summed).  Until November 2026 3D counted the stored
  particles: half the charged count on a positives-only grid, the first
  species of a collection without a combined grid -- ranks unchanged, but
  the Poisson width and a threshold normalization's N_trk scale off (toy,
  N_trk >= 60: 60-100% dN/deta 98 instead of 17);
  tests/test_centrality_3d_estimator.py;
- anchored to the total cross section by `resolve_anchor` (fraction f,
  N_ref, {b_max, sigma_tot} in fm², or {sigma_eff, sigma_tot});
- bins beyond the anchor get zero weight, and bins below `--min-cent-weight`
  are dropped from the output;
- Poisson weights are each event's probability to land in a class, with
  edges from the total-cross-section CDF (1-f) + f * F_sim (the integer
  count at an edge split in proportion, so classes cover exactly their
  percentile range); rows are NOT
  renormalized, so a class's summed weight is n_ref x width whatever other
  classes the record lists (until November 2026 single-class records gave
  every event weight 1);
- the class edges, and a record's `centrality.normalization`, are estimated
  from the simulated events, so each jackknife replicate rebuilds them from
  the events it keeps (`weights.CentralityWeights`, one per estimator
  multiplicity, shared by its records; the anchor's f is external and
  stays).  Until November 2026 the weights were fixed from the full
  sample: <N> per class came out with 2-4x too small an error (toy: 3-5x
  at 5-60%), flow ~1.0-1.1x (found by the isobar analysis, zr96c2).
  Errors and covariances change, values do not.  With sharp edges
  (`--cent-method simple`) a replicate also re-ranks a few kept events
  across each edge, so the error of a quantity whose per-event noise is
  uncorrelated with the estimator (v_n) is conservative by ~1.2 (toy, 5-10%
  classes of 1500 events); the Poisson weights (the default) are smooth
  and calibrated (tests/test_jackknife_centrality.py).  The Poisson edges
  are searched from the full sample's crossings, and each edge is computed
  once per sample (2.1 s -> 0.5 s for 40k events and 16 classes, 0.2 s per
  replicate);
- importance-sampled campaigns (a container's `event_weights`, w = 1/P of
  an event accepted with probability P from its initial-state centrality;
  iEBE-MUSIC docs/importance_sampling.md): every event average takes w
  (`combine_weights`), and so does the centrality: the edges count each
  event w times (Poisson: the weighted mean CDF; sharp: an event occupies
  w of the count axis and is shared across an edge), a threshold
  normalization counts sum w, and the sample's coverage is f = sum w /
  n_ref with n_ref the campaign's exact total from the adapter's anchor
  (iebe_music: n_collided / coverage of its first phase).  f may exceed 1:
  sum w only estimates the draws, dominated by the few heavy (rarely
  accepted) events, so a fluctuation keeps the exact n_ref and the most
  peripheral events fall beyond 100% (`resolve_anchor`; until December 2026
  clamped to f = 1, n_ref = sum w, which widened every class by f: the next
  Pb-Pb campaign's shared list has sum w = 1.11 n_drawn, +1.4 sigma, and a
  90-event prefix f = 1.13, 0-5% holding 0-5.7%).  An anchor's
  `covered_cent` (a selection that accepts nothing beyond it) empties the
  percentile classes reaching beyond it (classes in track count are not
  checked against it); classes a few percent inside such a cut are
  biased (initial and final orderings differ), so campaigns use a floor on
  P instead.  A replicate keeps the share of n_ref of the events it keeps
  (the selection does not depend on the id).  Floors on the number of
  events (`--min-cent-weight`, the two events of a unit-multiplicity cell)
  count simulated events (the class weights without w); errors are the
  jackknife's, so the effective size enters by itself.  Unit weights give
  the unweighted results (sharp edges: when the edges fall on whole events).
  tests/test_toy_mc_importance_sampling.py (weight k = k copies, exactly;
  a weighted toy subset reproduces the full sample per class, the subset
  without its weights does not; a hard cut), tests/test_sim_package.py
  (run_pipeline: weight k = k copies to 1e-10).  zr96c2 dp0001 (CE) with a
  simulated selection (P = 1, 0.4, 0.15 at 0-10, 10-30, 30-100% of TRENTo
  multiplicity, 1189 of 3885 events): 89 flow observables within 2.9 sigma
  of the full sample, the 0-10% classes equal with equal errors.

Central values are the full-sample estimates; errors and the covariance
come from a delete-block jackknife (20 blocks by default).  The jackknife
bias estimate (N−1)(θ̄ − θ) is a diagnostic (`jk_bias`; the run reports
values where it exceeds the error): for a smooth estimator it is O(1/N),
far below the error, and for a non-linear one near a singularity (v_n{4}
near c_4 = 0, ratios) the correction is unstable (zr96c2 dp0001, v2{4}
0-5%: 0.012 uncorrected, 0.199 corrected, error 0.060).  Until November
2026 the bias-corrected value θ̂ = Nθ − (N−1)θ̄ was reported.
- Blocks (`--jk-blocks`): by event id when the container has
  `meta['event_ids']` (block b: id % n_blocks == b), else contiguous in
  container order.  With common random numbers (event id k has the same
  seed at every design point) the replicates of different points then
  delete the same seeds and give the cross-point noise covariance directly,
  whatever events are missing.  The output records `jk_block_rule`;
  compute_ratios warns when its two sides differ.

## Conventions and traps (each was a real bug once)

- **Output layout**:
  - cores return harmonic-major arrays; v2 is index `harmonic - 1` for
    multi-harmonic cores;
  - single-row cores index by bin (`pipeline_dispatch.SINGLE_ROW_KEYS`,
    shared by run_pipeline and the toy harness);
  - differential cores are `(h-1)*n_bins + b`, all of them (until November
    2026 the 2D `vn2_single_diff_pT` core emitted `h*n_bins + b`, so
    run_pipeline returned v_{n-1}(pT); the toy harness followed the core).

  `run_pipeline` asserts labels == values before writing; keep that check.
- **3D spectra and grid cells**: measurement bins need not follow the grid.
  Spectra count cut cells by overlap fraction (`QGridData.acceptance_fractional`:
  uniform in eta, uniform in pT^2, i.e. constant invariant yield), all pT
  bins of a window in one pass (`QGridData.spectrum_counts`, equal to the
  per-bin sums; one pass per bin took 6 min of a 40k-event O+O run).  A
  cell that a bin covers only in part is shared among its bins by a local
  model of the class-averaged spectrum, exp(s m_T) times the window's
  dy/deta Jacobian, slopes fitted to the neighbouring cells
  (`analysis/spectra_shape.py`, in the spectra core: per class, inside the
  jackknife; 2D and 3D).  Every cell keeps its count, and bins of whole
  cells are unchanged.  Until November 2026 the share was flat in pT^2 (3D)
  or pT (2D), and three ATLAS bins inside one 0.2 GeV cell gave sim/data
  0.82, 1.01, 1.39; tests/test_toy_mc_spectra_subcell.py.
  A bin wholly outside the container's pT range is NaN (undefined, so
  `observable_selection` rejects it); one inside the range without particles
  is 0 with the error of one particle (below), one across the edge keeps the
  part inside.  Until December 2026
  bins above the range gave 0 with zero error (2605 points, up to 300 GeV, in
  a Pb+Pb row on a 10 GeV grid), which the selection read as exact.
  `ratios.side_normalized` sums only the bins of its integral, since the
  others may be NaN.
  Empty bins: 0 in every replicate, so the jackknife gives no error.  The
  dispatch entry's `empty_error_fn` (`spectra_empty_error`) gives the yield
  of one particle, y1 = sum(w^2/n) / (sum w)^2 (class weights w, n
  particlizations: the yield at which the effective count is one) times what
  a particle counts, to every bin whose cells hold less than that: no
  particle, or only those of events of negligible weight (values of ~1e-49
  from the tail of a Poisson edge).  A bin that cuts a cell with particles
  is not empty, however small its share.  Added in quadrature, independent
  per point: `errors` and `covariance` include it, `empty_error` holds it
  (replicates cannot show it: `covariance_from_replicates(jk_replicates,
  empty_error)`); compute_ratios divides a numerator's by the denominator
  and gives NaN over an empty denominator; collect_campaign stacks it.
  Until December 2026 such points were 0 +- 0 or ~1e-50 +- 1e-50 (590 in a
  Pb+Pb row, pT > 2.6 GeV).  tests/test_empty_spectra_points.py.
  `acceptance()` snaps to whole cells; it is fine for ratios like v_n but
  not for yields, which use the fractional overlap too (dN/deta windows
  off the grid, e.g. shifted p+Pb windows).  A rapidity window (dN/dy,
  no eta) takes the species' mass per pT cell (`window_weights`);
  a mixture (charged) gives NaN.  Until November 2026 it gave 0 on 3D;
  <pT> in a rapidity window (identified species) gave 0/0 until then.
- **pT windows that cut a cell** (yields and <pT>, integrated or per bin,
  2D and 3D; ATLAS O+O pT > 0.27 GeV on 0.2 GeV 3D cells and 0.05 GeV 2D
  cells): `_linear_sums_2d` / `_linear_sums_3d` sum each window with the
  cut cell at its flat share (uniform in pT^2) and attach a `pt_subcell`
  block; the core (`_pt_subcell_corrected`) replaces the flat share by the
  share of the spectra model above (`spectra_shape.window_shares`, all
  windows at once; the pT-weighted share for sums of pT), per class and
  jackknife replicate.  The share of a density applies to the whole cell's
  count in the window: in a y window mapped onto an eta grid the count in
  the window mapped at the part's pT carried <dy/deta>_cell /
  <dy/deta>_part (-0.6% at y_pi pT > 0.27).  Toy, 0.2 GeV cells: 3D eta
  windows within 0.1% of the particle level, y windows within 0.5% (each
  cell's window mapped at its centre, as with whole cells); 2D within
  0.35% on 0.05 GeV cells.  Until November 2026 an integrated 3D <pT> and
  every 2D yield and <pT> snapped the window to whole cells (pT > 0.27 on
  0.2 GeV cells: <pT> from 0.4 GeV, +16%; 2D yields -24%), and 3D yields
  and per-bin <pT> kept the flat share (+-3%);
  tests/test_toy_mc_pt_cut_cells.py.  dE_T/deta takes the flat share on
  3D and whole cells on 2D (no record cuts a cell); pT fluctuations take
  whole cells on 3D (unit weights) and on 2D the flat share of a cut cell,
  as below.
- **pT fluctuations** (`mean_pT_fluctuations`, key pT_fluct; value_type
  `sqrt_<dpt1_dpt2>_over_<pT>`, sqrt(<Delta pT_i Delta pT_j>)/<<pT>>,
  `<dpt1_dpt2>`, the covariance in GeV^2 (a (MeV/c)^2 header loads as
  GeV^2), or `<dpt1_dpt2>/<pT>^2`, the covariance over the squared mean
  (STAR's isobar <delta pT^2>/<pT>^2); ALICE 1307102, STAR 681688, 1216565, 1712047, 3141716;
  `fluctuations` is for conserved-charge cumulants and stays
  undispatched): each particle carries its probability to be in the
  record's window (2D: the eta-window Jacobian over the flat-y plateau
  times the pT-cell share; 3D: the overlap share of a cut cell), and the
  distinct pairs come from the second-weight sums (Σa², Σa² pT, Σa² pT²;
  `compute_pT_fluct`).  `averaging`: `pairs` (ALICE, the default: all
  pairs of the class pooled, deviations from the mean pT of all particles)
  or `events` (STAR: the mean of the events' pair averages, deviations from
  and normalization by the mean of the event means; they differ when the
  multiplicity varies across the class).  `multiplicity_baseline` {eta,
  pT}: deviations from the mean pT at the event's multiplicity in those
  windows (a linear regression within the class), STAR's <<pT>> fitted vs
  N_ch or computed per reference-multiplicity bin; the normalization stays
  the class mean.  A container event of `nsamples` particlizations
  (JETSCAPE 2D: median 82) gives each particle weight a/nsamples, so the
  self-pair sums take 1/nsamples^2.  Until November 2026 they took
  1/nsamples (JETSCAPE Au+Au 200: sqrt(C)/<<pT>> from -0.01 to -0.08, which
  the clipped root hid as 0; now 0.7-1.1 x STAR, and 0.84-1.04 x ALICE
  Pb-Pb 2.76 TeV), an eta window gave NaN on 2D, dy mode ignored the pT
  window, 3D took whole cells (and an upper limit on a cell edge the next
  cell too: pT 0.15-2.0 on 0.2 GeV cells summed 0.2-2.2), and STAR records
  were computed with ALICE's averaging and the class mean.  `particles:
  AB` (STAR 2937844): the pairs i in subevent A, j in B, deviations from
  the mean pT of the record's window (`compute_pT_fluct`'s `sub`; the
  particles in both windows removed on 2D);
  tests/test_toy_mc_fluct_et.py (2D eta windows within 2-6% of the brute
  force, 3D exact on cell edges and within 3% across cut cells, oversampled
  events, two subevents exact on 3D).
- **Charge-scaled 3D grids**: normalized observables (flow, correlations,
  mean pT and its fluctuations) are computed on unit weights
  (`pipeline_dispatch._unit_weights`); only `ABSOLUTE_KEYS` keep the
  charge factor.  Their self-correlation terms assume unit weights
  (tests/test_charge_scaled_grids.py).
- **Cumulants of a particle of interest** (`analysis/correlators.py`):
  `vn2_single`, `vn4_single` and their pT/eta-differential keys correlate
  the particle of interest (record species and acceptance; each
  differential bin narrows it) with the charged reference (record
  acceptance; pT from `flow_reference.pT` and eta from one
  `flow_reference.eta` window when given: CMS 2075415, reference |eta| <
  2.4 for particles in |eta| < 1).  Sums over distinct
  particles come from inclusion-exclusion over set partitions, valid for a
  POI inside, partly inside or outside the reference and for the 2D
  Jacobian weights.  v'{2} = d2/sqrt(c2), v'{4} = -d4/(-c4)^(3/4); a
  charged record gives v{2}, v{4}.  v'{6} = d6/(4 v{6}^5) and v'{8} =
  -d8/(33 v{8}^7) (`vn6_single_diff_pT`, `vn8_single_diff_pT` and the eta
  keys; CMS 1716441 v2{6}(pT), v2{8}(pT)): d_{2k} has each term of c_{2k}
  with the POI in each of its correlators, <<6'>> and <<8'>> from the
  generating function (`correlators.roles_distinct_sum` over
  `flow_pt.distinct_gf`); tests/test_toy_mc_vn68_poi.py (exact against
  explicit tuples; POI = reference gives v{6}, v{8}).  The 3D prepares get the unselected
  container (`selects_species`).  Until November 2026: 2D ignored the
  species, v_n{4}(pT) was (v' v^3)^(1/4) with an unbalanced four-particle
  term, v_n{4} ignored the record's pT window, and 3D v_n{2}(pT)
  correlated each bin with itself.
  v_n{4} needs Q_{2n} only in weight-squared self-correlation terms
  (relative order 1/M_eff, M_eff = (sum w)^2/sum w^2); a container that
  does not store it drops them with a printed note (v3{4} on 2D JETSCAPE
  containers, n <= 5, M_eff ~ 2e4: < 1% of c3{4}).  SC(m,n), a small
  difference, refuses a missing Q_{m+n} instead.  v_n{6} and v_n{8} are
  exact weighted distinct-particle sums on 2D and 3D
  (`correlators.reference_cumulant_arrays`; set partitions aggregated by
  block type), every order weighted by its tuple count; harmonics beyond
  the stored ones enter only coincidence terms and are dropped with a note.
  Until November 2026 the 2D cores required an integer multiplicity, which
  the weighted M never is, so <6> and <8> were 0 (v{6} = (3/4)^(1/6) v
  without fluctuations, either sign with them); the 3D core averaged <6>
  over events unweighted; and a 3D prepare without Q_3n returned None,
  crashing the group's jackknife (tests/test_toy_mc_vn68_2d.py,
  tests/test_missing_harmonics.py).
- **Combinations of cumulant orders** (`cumulant_combination`: ratio,
  difference with optional `scale`, gamma1 = -6 sqrt2 v{4}^2 (v{4} - v{6}) /
  (v{2}^2 - v{4}^2)^{3/2}, mean_flow <v_n> = sqrt((v{2}^2 + v{4}^2)/2) and
  flow_fluctuation sigma_{v_n} = sqrt((v{2}^2 - v{4}^2)/2) (ALICE 2825785,
  signed squares and roots), square sign(v) v^2 of one order (STAR's <v_n^2>
  = c_n{2}); `two_particle` for a gapped v{2} term, with
  its own `flow_reference` when it has one (CMS's 2PC, 1-3 GeV/c associated);
  `harmonics` for terms of different harmonics, v3{2}/v2{2} = orders [2, 2],
  harmonics [3, 2]): computed
  by `vn_cumulant_combination` from its terms, each the record as an
  ordinary v_n{2k} record (`dispatcher.combination_terms`), on the same
  events inside the jackknife; one value per class (`SINGLE_ROW_KEYS`); a
  zero denominator gives NaN; tests/test_toy_mc_cumulant_combination.py.
- **Pair gaps** (`eta_gap` without subevents, cumulant order 2: the
  two-particle correlation functions of ATLAS and CMS, 2 < |Delta eta| < 5;
  STAR's Delta eta > 0.05 and > 1, pair by pair): on 3D containers only
  pairs beyond the gap are correlated (`_pair_gap_arrays_3d`): the pairs of
  eta cells i, j weighted by the fraction of their particle pairs with
  |Delta eta| > gap, exact for particles uniform within cells
  (`QGridData.pair_gap_fractions`), self-pairs removed; per-eta-cell sums
  over each window's own cells (`_row_sums`), F applied once, and the
  per-event sums cached on the container by (species, windows, bins, gap):
  they do not depend on the class.  On 2D containers
  the gap only removes self-pairs, which the distinct sums do.  Until
  November 2026 the gap was not applied on 3D.  A gap where the paper
  describes subevents either side of mid-rapidity is curated as
  `particles: AB` instead.  No reference pairs gives NaN;
  tests/test_toy_mc_pair_gap.py.
- **Two-subevent v_n{2} on 3D grids** (`prepare_vn2_gap_3d`): a subevent
  window that cuts a cell takes it with its overlap fraction (each subevent
  sum enters linearly), and cells inside both windows give their expected
  self-pairs sum f_A f_B Q0; windows on cell edges are unchanged.  ALICE's
  |Delta eta| > 1.4 subevents (0.1 wide) on a 0.2-wide O+O grid gave 0
  until November 2026 (edge snapping: one window a whole cell, the other
  none).  No pairs (an empty subevent) gives NaN, not 0;
  tests/test_toy_mc_gap_subcell.py.
- **Symmetric cumulants** (`sc_mn`, `analysis.correlators.sc_arrays`):
  SC(m,n) = <<4>>_{m,n,-m,-n} - <<2>>_m <<2>>_n over distinct particles
  (2D Jacobian weights or 3D unit weights), event weights the numbers of
  4-tuples and pairs; needs Q_{m+n} (the prepare raises otherwise).
  tests/test_toy_mc_sc.py (also two subevents, and SC(k, l, m): explicit
  tuple sums on 3D, the third cumulant of mode-coupled toy events).  Until November 2026 it used |Q_n|^2/M^2 (no
  self-correlation removal), ignored the pT window and the 2D weights,
  never normalized, and read SC of three harmonics as SC of the first two.
- **Scalar product / event plane, differential** (`vn2_sp_diff_*`, which
  also serve event_plane records that declare a `flow_reference`): the
  POI is the record species per bin; the reference is charged hadrons in
  the `flow_reference` windows (mirrored or segmented per bin; default the
  record window), pT from the reference block.  |Q_ref|^2 loses Sum w^2
  (`dQ0_ref`), Re<q_poi Q_ref*> the particles in both samples (2D:
  Sum w_poi w_ref; 3D: the POI count inside the reference, zero for a POI
  outside it).  `selects_species`; tests/test_toy_mc_sp_poi.py.  Until
  November 2026 2D ignored the species and the reference and subtracted
  Sum w (charged v2(pT) ~1.6x too high, or ~1e30), and 3D used an
  identified-only reference (identified records gave 0) and kept the
  POI's own particles for a reference overlapping it (STAR TPC halves).
  The integrated `vn2_sp` uses the differential prepares with one bin
  (the record's pT) and keeps its normalization; until November 2026 its
  3D prepare took all pT and ignored the species and `flow_reference`,
  and its 2D reference took the record's pT.
  A forward-detector reference (FCal, HF, BBC, EPD, RXN, Octagon) states
  `pT: {min: 0.0, max: 100.0}`; without it the reference takes the
  record's pT (until November 2026 ATLAS v_n(eta) at 4 < pT < 8 GeV had a
  near-empty FCal reference).  The reference amplitude is a signed root of
  its power (below); an empty reference or a bin without POI particles
  gives NaN.
  <(q_poi/n_poi) Q_ref*> and the reference power are averages over the
  events that hold a particle of the bin (`_poi_event_weights`; also the odd
  v1, `_sp_harmonic1`): an event without one has no q_poi/n_poi.  Until
  December 2026 such events counted as 0, and v_n came out multiplied by the
  share of events with a particle: 0.06 instead of 0.8 for v2 at 3.75-4 GeV
  in 40-50% of a Pb+Pb row of steep spectra (167 samples per event), and
  any identified species on single events.  The tests' own particle-level
  reference counted them the same way.  The power is taken over the same
  events because they hold more particles than the class (a wide class
  otherwise 15% high).  Events worth less than a tenth of a typical event
  of the class (the tail of its Poisson edges) count as none: NaN, not
  ~1e-200.  A bin whose particles are all in one jackknife block (one
  event) is undefined in the full run too: the replicate without it is NaN
  and the error came out ~1e-9 (`one_block: undefined` in the dispatch
  entry; for every observable `jk_undefined` counts such replicates, whose
  points have too small an error).  Ratios of sums (cumulants,
  `vn2_gap_poi`, `vn2_sp`, the _means forms) never averaged over empty
  events.  tests/test_toy_mc_sp_sparse.py.
- **Tuple counts** (`correlators.tuple_count`, in `distinct_sum`,
  `symmetric_distinct_sum`, `flow_pt.distinct`, `distinct_gf`: every
  correlator over distinct particles): the weighted number of k-tuples of an
  event with fewer than k particles is exactly 0.  Inclusion-exclusion
  leaves ~1e-16 of its terms, and until December 2026 a class without a
  tuple gave residue over residue: v2{2} = -1.2e9, or a ratio that looked
  fine (1.76 or 0.17, depending on the last bit); 8 to 160 points of a steep
  Pb+Pb row (mode coupling, `vn2_single_diff_pT`, flow-vector
  fluctuations).  A new estimator with its own count must do the same
  (`v1_even.drop_rounding`).  Test for it by running twice, the second time
  with nsamples x (1 + 1e-13 x a random integer per event): real values hold
  to 1e-6, residue does not.  tests/test_tuple_counts.py.  That run does not
  show the numerator's residue: flow vectors stored in single precision give
  |Q_n|^2 - 1 = 1e-7 for one particle, the same in both runs.  An event
  without a tuple therefore adds nothing to a numerator either
  (`correlators.class_average`, the average of every estimator of this kind;
  until December 2026 7e-13 over the pairs of an event of weight 1e-22:
  v_2 = 1.6e9, 1e282 at worst).
- **Points that only events outside the class define**
  (`analysis/class_members.py`; every estimator, run_pipeline and the toy
  harness): the class weights of the Poisson method reach 1e-250, and a ratio
  of sums over particles or tuples in a bin that no event of the class fills
  was the value of an event outside it, with an error that could look good
  (v_4{Psi_22} = -0.107 +- 0.007).  An event belongs to the class if its
  weight (without importance weights) is at least a tenth of the largest; a
  point that is undefined on those events alone is NaN.  The value of any
  other point is unchanged, the average over all events with their weights.
  The replicates apply the same rule, so `jk_undefined` counts the blocks that
  held a point up; it is evaluated there only for the classes of a record in
  which either half of the sample loses a point (`full_sample_values`).  Until
  December 2026 370-930 of 61,300 points per row (two-subevent, cumulant and
  integrated scalar-product v_n, radial flow, mode coupling, flow-vector
  fluctuations, even v1) in the steepest rows of the Pb-Pb EoS + structure
  campaign.  It works only for cores that return NaN, not 0, without particles:
  <pT>, yields and dE_T/deta of a class without events, and the differential
  `vn2_gap` keys without pairs, returned 0 until then.  A spectrum of 0 is a
  value.  tests/test_class_members.py.
- **Signed roots**: every v_n from a cumulant or a reference power keeps
  its sign: v{2} = sign(c2) sqrt|c2|, v{4} = sign(-c4) |c4|^(1/4), v{6} =
  sign(c6) |c6/4|^(1/6), v{8} = sign(-c8) |c8/33|^(1/8)
  (`correlators.vn_from_cumulant`); a POI flow divides by the signed
  reference (v'{2} = d2/v{2}, v'{4} = -d4/v{4}^3), a scalar-product or
  amplitude estimator by sign(P) sqrt|P|; likewise sqrt(<Delta pT_i Delta
  pT_j>)/<<pT>> and the radial-flow v0 (until November 2026 clipped to 0
  and NaN).  Invertible (c = sign(v)|v|^k x
  norm), no NaN, and a jackknife replicate whose cumulant crosses zero is
  kept (a NaN replicate is replaced by the full-sample value, shrinking the
  error).  Near c = 0 the root's slope diverges, so errors on v there are
  non-Gaussian.  Until November 2026 v'{4} dropped the sign of -c4 and a
  non-positive reference power or amplitude gave NaN;
  tests/test_signed_roots.py.  (The JETSCAPE replica vn2_single_mor keeps
  JETSCAPE's clipping.)
- **Charge factors**:
  - 2D JETSCAPE containers hold positive charges only, so charged
    quantities take ×2, and self-correlation terms take ×CF², consistently;
  - containers with `pdg_ids`, and 3D species grids (`MultiSpeciesGrid`),
    resolve exact charges; a positives-only set gives pbar from p by
    charge symmetry (until November 2026 3D summed both charges and
    then applied x2);
  - `QGridData.positives_only=False` for grids that already hold all
    charged hadrons.
- **Centrality order**: the sort is by descending multiplicity. The first
  bin starts at the record's lower edge, not 0.
- **Integrated records never get differential bins**:
  `extract_differential_bins` returns none for `dimensionality: integrated`.
- **Experimental scales**: percent columns (units `%`, a `(%)` in the
  column name, or `*100`) and MeV headers are normalized in
  `load_experimental`.  A record's `value_scale` (required by
  validate_metadata for pre-scaled headers) replaces the percent guess,
  so a column is never scaled twice.
- **Rapidity with an assumed mass** (`kinematic_range.y.mass`, e.g. PHOBOS
  y_π): the window is converted per species and pT (2D:
  `rapidity_window_extent`) or per pT cell (3D: `acceptance_rapidity`,
  `window_weights(var='y', mass=...)`).  Implemented for spectra, yields
  and <pT> (`dispatcher.MASS_ASSUMED_RAPIDITY_KEYS`); refused elsewhere.
- **Experimental errors**: `load_experimental` returns the total error, all
  HEPData components in quadrature (asymmetric: the mean of the two sides;
  `x%`: relative to the value).  Until November 2026 a third component was
  ignored and an asymmetric second one dropped.
- **Reproducibility**: outputs agree run to run to about 1e-16, not bit for
  bit (numpy SIMD reductions depend on memory alignment). Compare outputs
  with a relative tolerance, and containers exactly.
- **References by document index go stale**: record files change (records
  added, files split, records moved out of data/).
  - `run_pipeline --manifest` checks each `fpath`/`doc_index` pin against
    the entry's id and `centrality_classes`, and skips a stale pin rather
    than guessing.
  - `compare_postproc.py` checks inventory rows the same way.
  - Ratio links are checked by `tests/test_ratio_links.py`.

## Tests

`bash tests/run_all.sh`. The toy-MC tests (`tests/test_toy_mc_*.py`,
`analysis/toy_mc.py`) generate particles with known flow and spectra, push
them through the production path, and compare with particle-level
estimators. They need no external data. A new observable or core needs a
toy test, and its output layout registered in `toy_mc._extract_with_ncent`.
