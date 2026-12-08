# LHC Intelligent Anomaly Detection

A scientific machine-learning research prototype for studying unusual patterns in proton–proton collision-like events. The original experiments include synthetic collision-like data, Isolation Forest, a PyTorch autoencoder, XGBoost baselines, SHAP analyses, robustness studies, a Streamlit dashboard and a C++ invariant-mass utility.

## Existing research prototype

The original source and experiment outputs are stored in 13 `.tar.xz` bundles. Extract them into the repository root to restore the original project:

```bash
# Linux / macOS
for f in lhc-source-*.tar.xz; do tar -xJf "$f"; done
```

On Windows PowerShell:

```powershell
Get-ChildItem lhc-source-*.tar.xz | ForEach-Object { tar -xJf $_.Name }
```

## CMS Open Data research extension

The directly browsable `cms_open_data/cms_lhc.py` pipeline targets the CMS Open Data Portal's **Run2012C_SingleMu Run-1 NanoAOD-like research ntuple** ([official record cms-31133](https://opendata.cern.ch/record/cms-31133)). The portal lists 85,731,835 events, 157 ROOT files and 206 MiB. This is a Run-1 research ntuple, not the standard Run-2/Run-3 NanoAOD format.

### Capabilities

- Chunked ROOT TTree inspection and ingestion using Uproot/Awkward.
- CMS-schema-aware muon, dimuon, jet, MET, primary-vertex and track feature engineering.
- Run/event IDs retained as metadata and excluded from model features.
- Parquet extraction and optional good-lumisection filtering.
- Isolation Forest and novelty Local Outlier Factor anomaly-ranking models.
- Reproducible controlled-feature-perturbation benchmarks with ROC-AUC, average precision and precision@k.

### Quick start

```bash
cd cms_open_data
pip install -r requirements.txt

# Download the merged ROOT file from the official CMS Open Data record's Files and indexes section.
python cms_lhc.py inspect data/raw/Run2012C_SingleMu_merged.root
python cms_lhc.py extract data/raw/Run2012C_SingleMu_merged.root --max-events 100000
python cms_lhc.py train --input data/processed/cms_run2012c.parquet --max-rows 100000
python cms_lhc.py score --input data/processed/cms_run2012c.parquet --max-rows 100000
python cms_lhc.py benchmark --input data/processed/cms_run2012c.parquet --max-rows 100000
pytest -q
```

### Validation and scientific limitations

The offline tests cover deterministic perturbation generation and the separation of event identifiers from model features. The project has a ROOT ingestion path, but **a downloaded CMS ROOT file has not yet been processed in the authoring environment**; actual CMS branch compatibility and real-data validation therefore remain unverified.

Controlled perturbation metrics measure only detection of artificial feature corruptions. They are not physics-truth labels, evidence of detecting genuine rare processes, or a physics discovery claim. Unsupervised scores are rankings, not calibrated probabilities. This independent student research prototype is not an official CERN/CMS analysis or trigger implementation; CERN/CMS do not endorse its results.

See [cms_open_data/README.md](cms_open_data/README.md) for methodology and limitations.
