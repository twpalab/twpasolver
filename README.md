# twpasolver

[![PyPI](https://img.shields.io/pypi/v/twpasolver)](https://pypi.org/project/twpasolver/)
[![Python versions](https://img.shields.io/pypi/pyversions/twpasolver)](https://pypi.org/project/twpasolver/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24680845.svg)](https://doi.org/10.5281/zenodo.24680845)

Simulation of traveling-wave parametric amplifiers (TWPAs) with coupled mode equations (CMEs).

> **Scope:** this release simulates **kinetic-inductance TWPAs (KI-TWPAs)**. The cells of the line can be any linear
> circuit, but the only nonlinearity is that of a kinetic inductance. Josephson-junction devices are not
> supported yet.

- **Circuit models**: lumped and distributed elements, composed into unit cells, supercells and multi-segment devices.
  ABCD/S/Z parameters of any two-port network. User-defined models are supported.
- **Linear response**: Bloch wavenumber, attenuation and impedance, stopbands, transmission.
- **Two gain models**:
  - `simple`: the traditional forward-only CMEs of a homogeneous line. Fast, for quick sweeps and comparison with
    the literature.
  - `bloch`: forward and backward waves in the exact Bloch-mode basis of the loaded line, with reflections at the
    ends from arbitrary connectors and internal reflections at the junctions between segments.
    Port-resolved gains (S21, S12, S11, S22). Equivalent to harmonic balance simulations in preliminary testing.
- **Mode sets** Automatically builds all 3WM and 4WM interactions with any number of modes and independent tones
  (pump harmonics, frequency conversion sidebands, multiple pumps), with the rotating-wave terms found exactly.

## Documentation

Tutorials, physics notes and the API reference: <https://twpalab.github.io/twpasolver/>.

## Installation

```bash
pip install twpasolver
```

The CME solvers are compiled with Numba and cached to disk on first use. Run the warmup once after installing to
compile them up front (a few minutes), instead of the first time you run an analysis:

```bash
twpasolver-warmup
```

For development, clone the repository and install with Poetry and the pre-commit hooks:

```bash
git clone https://github.com/twpalab/twpasolver
cd twpasolver
poetry install --with docs,analysis
pre-commit install
```

## Example

The gain of the kinetic-inductance TWPA used in the tutorials, at the pump that best phase matches the 4-12 GHz band:

```python
import numpy as np
from twpasolver import TWPAnalysis

an = TWPAnalysis(twpa="docs/source/notebooks/imskit_v3_holotype.json", freqs=(0.2, 40, 2e-3))
pm = an.phase_matching(signal_freqs=(4, 12, 0.1), pump_freqs=(14, 18, 0.05))
result = an.gain(np.linspace(4, 12, 151), pump=pm.optimal_pump_freq, model="bloch")
print(f"pump {pm.optimal_pump_freq:.2f} GHz, mean gain {result.bandwidth()['mean_gain']:.1f} dB")
result.plot()
```

## Citing

If you use twpasolver in published work, please cite it through its DOI, [10.5281/zenodo.24680845](https://doi.org/10.5281/zenodo.24680845) (all versions; the GitHub "Cite this repository" button gives BibTeX and APA from `CITATION.cff`).

## Acknowledgements

twpasolver was developed within the [DARTWARS](https://cordis.europa.eu/project/id/101027746) project (Detector Array
Readout with Traveling Wave AmplifieRS), which has received funding from the European Union's Horizon 2020 research
and innovation programme under the Marie Skłodowska-Curie grant agreement No. 101027746.

## License

twpasolver is licensed under the [Apache License 2.0](https://github.com/twpalab/twpasolver/blob/main/LICENSE).
