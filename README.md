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

A separate modular extension targets the CMS Open Data Portal's **Run2012C_SingleMu Run-1 NanoAOD-like research ntuple** ([official record cms-31133](https://opendata.cern.ch/record/cms-31133)). The portal lists 85,731,835 events, 157 ROOT files and 206 MiB. This is a Run-1 research ntuple, not the standard Run-2/Run-3 NanoAOD format.

**Download the modular source package:** [cms-open-data-research-source.tar.xz](cms_open_data/cms-open-data-research-source.tar.xz)

Extract the archive inside `cms_open_data/`, then install and run:

```bash
cd cms_open_data
tar -xJf cms-open-data-research-source.tar.xz
pip install -e ".[root,test]"

# Download ROOT file(s) from the official CMS Open Data record's Files and indexes section.
cms-lhc inspect data/raw/Run2012C_SingleMu_merged.root
cms-lhc extract data/raw/Run2012C_SingleMu_merged.root --max-events 100000
cms-lhc train --input data/processed/cms_run2012c_features.parquet --max-rows 100000
cms-lhc benchmark --input data/processed/cms_run2012c_features.parquet --max-rows 100000
pytest -q
```

### What the extension implements

- Chunked ROOT TTree ingestion using Uproot/Awkward and Parquet export.
- CMS-schema-aware muon, dimuon, jet, MET, primary-vertex and track feature engineering.
- Run/event IDs kept as metadata rather than model features.
- Optional good-lumisection filtering and data-quality checks.
- Isolation Forest and novelty Local Outlier Factor anomaly-ranking pipelines.
- Per-event robust feature-deviation evidence.
- Controlled feature-perturbation benchmarks and reproducible tests.
- GitHub Actions CI with ROOT-reading dependencies.

### Validation and scientific limitations

The extension's offline unit tests passed in the authoring environment (5 passed). Two ROOT integration tests are included but were skipped locally because Uproot/Awkward are not installed in that environment; CI installs these optional dependencies and runs them. **A downloaded CMS ROOT file has not yet been processed in the authoring environment**, so real CMS branch compatibility and full real-data validation remain unverified.

Controlled perturbation metrics only measure detection of artificial feature corruptions. They are not physics-truth labels, not evidence of detecting genuine rare processes, and not a physics discovery claim. Unsupervised scores are rankings, not calibrated probabilities. This independent student research prototype is not an official CERN/CMS analysis or trigger implementation; CERN/CMS do not endorse its results.

See [cms_open_data/README.md](cms_open_data/README.md) for detailed methodology and limitations.
