[![License: MIT](https://img.shields.io/badge/license-MIT-yellowgreen)](https://github.com/pdkit/pdkit/blob/master/LICENSE)
[![PyPI release](https://img.shields.io/pypi/v/pdkit.svg?label=release&color=blue)](https://pypi.org/project/pdkit/)
[![Python versions](https://img.shields.io/pypi/pyversions/pdkit.svg)](https://pypi.org/project/pdkit/)
[![CI](https://github.com/pdkit/pdkit/actions/workflows/ci.yml/badge.svg)](https://github.com/pdkit/pdkit/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/pdkit/badge/)](https://pdkit.readthedocs.io/en/latest/)
[![DOI](https://zenodo.org/badge/124572011.svg)](https://zenodo.org/badge/latestdoi/124572011)

# PDkit

**PDkit** is an open-source Python toolkit for managing and processing Parkinson's disease symptom performance data captured by high-frequency smartphone apps and continuous wearables. It provides reusable signal-processing, feature-extraction, and scoring methods across the digital biomarker pipeline, with a focus on therapeutic clinical trial delivery.

PDkit directly supports data from [cloudUPDRS](http://www.updrs.net), [mPower](https://parkinsonmpower.org/), [HopkinsPD](https://github.com/zad/HopkinsPD_Android), and [OPDC](https://www.opdc.ox.ac.uk/opdc-smartphone-app-tests-for-early-signs-of-parkinson-s).

Full API documentation is available on [Read the Docs](https://pdkit.readthedocs.io/en/latest/), and interactive walkthroughs with sample data are in the [`notebooks/`](notebooks/) directory.

## Capabilities & Documentation

| Modality / Stage | Key Classes & Functions | Documentation |
| :--- | :--- | :--- |
| Feature Catalog | All native & external (`tsfresh`, `scipy`, `librosa`, `pywt`) features | [Feature Reference](https://pdkit.readthedocs.io/en/latest/features.html) |
| Tremor & Bradykinesia | `TremorProcessor`, `TremorTimeSeries` | [Tremor](https://pdkit.readthedocs.io/en/latest/tremor.html) |
| Gait | `GaitProcessor`, `GaitTimeSeries` | [Gait](https://pdkit.readthedocs.io/en/latest/gait.html) |
| Finger Tapping | `FingerTappingProcessor`, `FingerTappingTimeSeries` | [Finger Tapping](https://pdkit.readthedocs.io/en/latest/tapping.html) |
| Voice & Dysphonia | `VoiceProcessor`, `ComprehensiveVoiceProcessor`, `pdkit.voice_features` | [Voice](https://pdkit.readthedocs.io/en/latest/voice.html) · [Voice Features](https://pdkit.readthedocs.io/en/latest/voice_features.html) |
| Reaction Time | `ReactionProcessor`, `ReactionTimeSeries` | [Reaction](https://pdkit.readthedocs.io/en/latest/react.html) |
| Batch & Clinical Scoring | `TestResultSet`, `TestResultSetOPDC`, `UPDRS`, `Clinical_UPDRS` | [UPDRS](https://pdkit.readthedocs.io/en/latest/updrs.html) · [Clinical UPDRS](https://pdkit.readthedocs.io/en/latest/clinicalUPDRS.html) |
| Quality & ML Utilities | `QoIProcessor`, `QuickTest`, `models`, `utils` | [QoI](https://pdkit.readthedocs.io/en/latest/qoi.html) · [QuickTest](https://pdkit.readthedocs.io/en/latest/quicktest.html) · [Models](https://pdkit.readthedocs.io/en/latest/models.html) |

## Installation

PDkit requires **Python 3.11–3.13**.

### From PyPI

```bash
pip install pdkit
```

### From GitHub (latest `master`)

```bash
pip install git+https://github.com/pdkit/pdkit.git
```

### Optional C Extensions (Recommended for Voice Analysis)

PDkit includes optional native C libraries — **`libeemd`** (Intrinsic Mode Function decomposition) and **`libclose_ret`** (Recurrence Period Density Entropy) — that substantially accelerate comprehensive voice feature extraction. Building them requires CMake ≥ 3.12, the GNU Scientific Library (GSL), and a C compiler:

**macOS:**
```bash
brew install gsl cmake
pip install pdkit
```

**Ubuntu / Debian:**
```bash
sudo apt-get update
sudo apt-get install -y libsndfile1 cmake build-essential libgsl-dev pkg-config
pip install pdkit
```

**Windows:**
```powershell
vcpkg install gsl
pip install pdkit
```

> **Fallback:** If CMake or GSL is unavailable during installation, PDkit automatically falls back to pure-Python implementations (`EMD-signal` and NumPy RPDE), which are slower but functionally equivalent.

### Development Install

```bash
git clone https://github.com/pdkit/pdkit.git
cd pdkit
python3 -m venv venv
source venv/bin/activate
make dev
```

## Quick Start

### Tremor

Calculate tremor amplitude and dominant frequency (defaulting to the CloudUPDRS format):

```python
import pdkit

tp = pdkit.TremorProcessor()
ts = pdkit.TremorTimeSeries().load(filename)
amplitude, frequency = tp.amplitude(ts)
```

Load data in the mPower format or compute power spectral density with Welch's method:

```python
ts = pdkit.TremorTimeSeries().load(filename, "mpower")
amplitude, frequency = tp.amplitude(ts, "welch")
```

Extract all tremor features via [`TremorProcessor.extract_features`](https://pdkit.readthedocs.io/en/latest/tremor.html#pdkit.tremor_processor.TremorProcessor.extract_features):

```python
features = tp.extract_features(ts)
```

### Bradykinesia

```python
import pdkit

ts = pdkit.TremorTimeSeries().load(filename)
tp = pdkit.TremorProcessor(lower_frequency=0.0, upper_frequency=4.0)
amplitude, frequency = tp.bradykinesia(ts)
```

### Gait

```python
import pdkit

ts = pdkit.GaitTimeSeries().load(filename)
gp = pdkit.GaitProcessor()

freeze_times, freeze_indexes, locomotion_freezes = gp.freeze_of_gait(ts)
frequency_of_peaks = gp.frequency_of_peaks(ts)
speed_of_gait = gp.speed_of_gait(ts)
step_regularity, stride_regularity, walk_symmetry = gp.walk_regularity_symmetry(ts)
```

### Finger Tapping

```python
import pdkit

ts = pdkit.FingerTappingTimeSeries().load(filename)
ftp = pdkit.FingerTappingProcessor()

mean_alt_dist = ftp.mean_alnt_target_distance(ts)
kinesia = ftp.kinesia_scores(ts)  # number of key taps
```

### Comprehensive Voice Features

PDkit includes comprehensive dysphonia feature extraction for Parkinson's screening (contributed by Alex Noble, Birkbeck, University of London), covering:

- Jitter and shimmer perturbation measures (22 features each)
- Mel-Frequency Cepstral Coefficients (MFCCs), log-energy, Δ, and ΔΔ
- Harmonics-to-Noise Ratio (HNR) and Noise-to-Harmonics Ratio (NHR)
- Glottis Quotient (GQ) via DYPSA glottal closure/opening instants
- Vocal Fold Excitation Ratio (VFER) and Glottal-to-Noise Excitation (GNE)
- Multi-level discrete wavelet (`db8`) energy, entropy, and TKEO features
- Nonlinear dynamics: Pitch Period Entropy (PPE), Detrended Fluctuation Analysis (DFA), Recurrence Period Density Entropy (RPDE), and Empirical Mode Decomposition (IMF) ratios

```python
from pdkit import ComprehensiveVoiceProcessor

vp = ComprehensiveVoiceProcessor("audio.wav")

# Vector + feature names + F0 contour
measures, names, f0 = vp.extract_voice_analysis_features()

# Or directly as a prefixed dictionary
features = vp.extract_voice_analysis_features_as_dict(pre="vat_")
```

### Process a Full Dataset

Extract features across all measurements (tremor, finger tapping, etc.) in a folder (for example `./tests/data`):

```python
import pdkit

trs = pdkit.TestResultSet(folderpath)
trs.process()

# Resulting DataFrame (rows = measurements, columns = features)
df = trs.features
trs.write_output(df, "features")
```

### UPDRS & Clinical UPDRS Scoring

**Unsupervised UPDRS clustering:**

```python
import pdkit

updrs = pdkit.UPDRS(data_frame)
updrs.write_model(filename="scores", output_format="csv")
score = updrs.score(measurement)

# Or initialize from a saved TestResultSet CSV
updrs = pdkit.UPDRS(data_frame_file_path=file_path_to_test_result_set)
```

**Supervised Clinical UPDRS (k-nearest neighbors):**

```python
import pdkit

clinical_updrs = pdkit.Clinical_UPDRS(labels_file_path, data_frame)
prediction = clinical_updrs.predict(measurement)

# Or initialize from a saved TestResultSet CSV
clinical_updrs = pdkit.Clinical_UPDRS(
    labels_file_path,
    data_frame_file_path=file_path_to_test_result_set,
)
```

## Publications & Citation

If you use PDkit in your research, please cite:

- Stamate C, Saez Pons J, Weston D, Roussos G (2021). *PDKit: A data science toolkit for the digital assessment of Parkinson's Disease*. PLoS Computational Biology 17(3): e1008833. https://doi.org/10.1371/journal.pcbi.1008833

An example of PDkit used in a clinical study of Parkinson's disease:

- Jha A, Menozzi E, Oyekan R, et al. (2020). *The CloudUPDRS smartphone software in Parkinson's study: cross-validation against blinded human raters*. npj Parkinson's Disease 6, 36. https://doi.org/10.1038/s41531-020-00135-w

```bibtex
@article{Stamate2021PDKit,
  author  = {Stamate, Cosmin and Saez Pons, Joan and Weston, David and Roussos, George},
  title   = {{PDKit}: A data science toolkit for the digital assessment of {Parkinson's} Disease},
  journal = {PLOS Computational Biology},
  year    = {2021},
  volume  = {17},
  number  = {3},
  pages   = {e1008833},
  doi     = {10.1371/journal.pcbi.1008833}
}
```

## Development & Testing

```bash
# Run the test suite
make test

# Build the source distribution
make package

# Build Sphinx documentation locally (zero-warning check)
pip install -r docs/docs-requirements.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```

Please see [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before contributing.

## License

PDkit is released under the [MIT License](LICENSE).
