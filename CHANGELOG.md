# Changelog

## Unreleased

- `twpasolver.quantum.quantum_response`: linearised quantum input-output model in the Bloch basis (gain, added
  noise, quantum efficiency, squeezing, entanglement) for uniform and segmented devices, with connectors and
  thermal inputs. Loss from the lossy supercell in the lossless basis (dissipation as noise via
  fluctuation-dissipation, loss-induced backscatter near stopband edges); weak modes near and inside stopbands
  on the fixed edge basis, as in the classical `bloch` model; all frequency points in parallel.
- `BlochSolverConfig.small_signal`: keep only the mixing terms of lowest order in the signal
  (`ModeSet.rwa_terms(power, small_signal=...)`). No pump depletion or compression,
  sidebands undriven; 1.5-2x faster on `extended_3wm`, gain unchanged at small signal.

## 0.1.1

- Supported Python versions are 3.10 to 3.13 (`requires-python = ">=3.10,<3.14"`), 0.1.0 also allowed 3.14,
  where it does not install.
- Citation: `CITATION.cff` with the Zenodo concept DOI (10.5281/zenodo.24680845), cited in the README and the docs.
- `twpasolver-warmup` reports each gain model with its compile time.

## 0.1.0

First release on PyPI. The analysis interface was redesigned; code written for 0.0.x needs porting (see the
tutorials for the new workflow).

### New

- `bloch` gain model: forward-backward CMEs in the exact Bloch-mode basis, with reflections, connectors, segmented
  devices (exact junction conditions), a fixed edge basis for modes close to stopband edges, and port-resolved
  gains `gain_db` (S21), `gain_db_12`, `gain_db_11`, `gain_db_22` with the external currents `a_in`, `a_out`,
  `b_in`, `b_out`.
- `ModeSet`: modes and frequency relations with any number of independent tones (`tones=` in `gain` and
  `phase_matching`); exact RWA terms on integer frequency vectors. `ModeSet.extended_3wm` builds the signal
  sidebands like the signal chain: for every order `m` the harmonic `s{m}` (`m s`) and its idler `i{m}`
  (`p - m s`, so `i2` is `p - 2s`, not `2i`), then their conversion products up to `n_sideband_conversion`;
  `n_signal_harmonics` now defaults to 0.
- `GainResult` and `PhaseMatchingResult`: the same fields for every model, `save`/`load` to HDF5, `plot`,
  `GainResult.bandwidth()`, `plot_currents()`, `mode(label)`.
- `TWPAnalysis.linear` (`LinearData`): Bloch parameters per segment, all stopbands in the grid, `k_star`; computed
  on demand and refreshed when the model or the grid changes. `k` follows the winding of the mode, so it is
  continuous across resonator notches and negative in left-handed bands.
- `Ports(input, output, Z_ext)`: connector models at both ends (`bloch` only); `TWPAnalysis.response()` gives the
  linear two-port response including them.
- User models: any `TwoPortModel` subclass that declares a `name` is accepted in cell lists and JSON files, also
  when defined after import; custom cells support the `bloch` model through `bloch_nl_elements()`
  (ports `PORT_IN`/`PORT_OUT` from `twpasolver.models`).
- `nl_scale` on `LCLfBaseCell` and `StubBaseCell`: nonlinear fraction of the line inductance (`bloch` couplings).
- `RKSolverConfig` and `BlochSolverConfig` for the integrator and the forward-backward solver; the
  `twpasolver-warmup` command compiles the kernels once.

### Changed (breaking)

- `TWPAnalysis(twpa, freqs, unit, ports)`: `freqs` is an arange tuple or a list/array (replaces `f_arange`/`f_list`
  and the `Frequencies` class); `ports=Ports(...)` replaces `port`, `port_out`, `port_Z_ext`.
- Analysis methods return results and store nothing: `data`, `data_file`, `save_data`, `load_data`,
  `update_base_data`, the auto-saving decorator and `parameter_sweep` are removed (save results with
  `result.save(path)`; a sweep is a loop).
- `gain(...)` returns a `GainResult`; `modes=` (a `ModeSet` or `"basic_3wm"`/`"basic_4wm"`) replaces
  `mode_array_config` and the mode-array registry (`get_mode_array`, `add_mode_array`); `idler_mode` is removed from
  `gain`; `pump` is required (no automatic pump estimate); `I_tuples_bwd` is on the physical position grid.
- `phase_matching(signal_freqs, pump_freqs, ...)` returns a `PhaseMatchingResult` with `optimal_pump_freq` (NaN
  when no pump is valid); its 4WM Kerr term uses `2 chi k_p`; pumps inside a stopband give NaN.
- The gain model `general_no_reflections` is now `simple`; the `general` forward-backward model and the `quantum`
  package are removed.
- `ModeArray`, `ModeArrayFactory`, `RWAAnalyzer` and `Mode` are replaced by `ModeSet`; sympy is no longer a
  dependency.
- Bandwidth and plots are methods of the results (`result.bandwidth()`, `result.plot()`); `TWPAnalysis` keeps
  `plot_response()`.
- `TwoPortCell.interpolate` defaults to `polar=False`; `ABCDArray` products and powers use NumPy
  (`matmul_2x2`/`matpow_2x2` removed); `model * n` validates `N`.
- The `twpasolver` logger no longer propagates to the root logger.
- Requires Python >= 3.10.

### Fixed

- `TWPAnalysis(twpa=...)`, `TWPA.from_file`, `read_file` and `save_to_file` accept `pathlib.Path` file names.
- A `TWPAnalysis` with connectors loads back from its JSON file; a failed JSON save keeps the previous file;
  `TwoPortCell.dump_to_file(writer="json")` raises instead of writing a file that cannot be loaded.
- Frequency inputs are validated: a single number is one frequency, a tuple is always `(start, stop, step)` and
  raises when it gives a single frequency (e.g. explicit pumps `(11, 12, 13)`), empty inputs raise, and the
  analysis grid needs at least two increasing frequencies > 0. `gain` copies `signal_freqs` and accepts a tuple;
  `thin` must be >= 1.
- `GainResult.bandwidth()` is independent of the order of the signal frequencies and works for a single one.
- A subclass of a model that adds fields without declaring its own `name` raises `TypeError` (it would load back
  as its parent without them).
- `TwoPortCell.interpolate` raises on non-increasing cell frequencies and always returns a new cell.
- `save_all_passes` no longer keeps extra copies of the pass history.
- Base data no longer goes stale after editing the model or the grid; `gain(Ip0=...)` no longer changes the model.
- Stopband detection independent of where the frequency grid ends; HDF5 saves no longer destroy the previous file
  on failure; complex `Z0` handled consistently in S-parameters; NaN results reported instead of passed silently.
- Phase matching of segmented devices (length-weighted per-segment mismatch with each segment's nonlinearity).
- Mode frequencies outside the grid of the linear response raise instead of using extrapolated
  wavenumbers.
- Mode currents along the line (`I_fwd`, `I_bwd`) come from the integrator's fourth-order dense output instead of
  a linear interpolation between its adaptive steps.
