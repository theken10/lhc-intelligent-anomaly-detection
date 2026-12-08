# LHC Intelligent Anomaly Detection

An offline scientific machine-learning prototype for studying unusual patterns in proton–proton collision-like events. Current reported experiments use controlled synthetic events. Real CMS NanoAOD validation is still pending.

## Get the project files

The project source and experiment outputs are stored in 13 \`.tar.xz\` bundles in this repository. Extract all bundles into the repository root to restore the project folder structure.

**Linux / macOS**
\`\`\`bash
for f in lhc-source-*.tar.xz; do tar -xJf "$f"; done
\`\`\`

**Windows PowerShell**
\`\`\`powershell
Get-ChildItem lhc-source-*.tar.xz | ForEach-Object { tar -xJf $_.Name }
\`\`\`

The original project README is preserved at \`docs/PROJECT_README.md\`. Source code, tests, configs, CI workflow, and CSV/JSON experiment outputs are included in the bundles. PNG plot files were intentionally omitted from the GitHub bundles to keep the upload smaller; the corresponding CSV/JSON experiment outputs are included.

## What is included

- Feature engineering for jet, muon, electron, missing transverse energy, and invariant-mass observables
- Isolation Forest, PyTorch autoencoder, and XGBoost baselines
- SHAP-based model interpretation and event-level anomaly explanations
- Benchmarking, robustness, drift, and contamination experiments
- Evaluation on anomaly categories held out from supervised training
- A NanoAOD ingestion path and a checker for validating real ROOT files
- A Streamlit dashboard and a small C++ invariant-mass utility

## Research status and caveats

This repository is a research prototype, not a validated CMS analysis or a trigger implementation. Main reported metrics come from synthetic data. The synthetic pileup and jet-energy-scale shifts are feature-table stress tests, not detector simulation. The NanoAOD reader has been exercised on a ROOT fixture generated from synthetic events; it has **not** yet been validated on a real CMS Open Data file.

Docker configuration and GitHub Actions CI are included. Check the Actions result for the current CI status; do not assume the image was manually validated on a local Docker daemon.

## Quick start

After extracting the bundles:

\`\`\`bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
python run_pipeline.py
\`\`\`

Run experiments:

\`\`\`bash
python run_experiments.py
\`\`\`

Run tests:

\`\`\`bash
pytest -q
\`\`\`

Run the dashboard after generating the pipeline outputs:

\`\`\`bash
streamlit run app/dashboard.py
\`\`\`

For real-data validation steps, see [data/README.md](data/README.md). Once a real CMS NanoAOD file is available, run:

\`\`\`bash
python check_nanoaod.py data/yourfile.root --score
\`\`\`

## License

Add a license before reuse or redistribution.


## Real CMS Open Data research extension

A separate \`cms_open_data/\` module adds a reproducible workflow for the CMS Open Data Portal's **Run2012C_SingleMu Run-1 NanoAOD-like research ntuple** ([record cms-31133](https://opendata.cern.ch/record/cms-31133)). The portal lists 85,731,835 events across 157 ROOT files (206.0 MiB). This Run-1 research ntuple is not the standard Run-2/Run-3 NanoAOD format.

New capabilities:
- Chunked ROOT TTree ingestion via Uproot/Awkward and optional good-lumisection filtering.
- Event-level features from documented muon, dimuon, jet, MET, primary-vertex and track branches.
- Run/event identifiers are retained as metadata and excluded from model inputs.
- Parquet extraction, Isolation Forest and novelty Local Outlier Factor.
- Controlled feature-perturbation stress tests with ROC-AUC, average precision and precision@k.

Quick start:
\`\`\`bash
cd cms_open_data
pip install -r requirements.txt
# Download ROOT file(s) from the CERN Open Data record's Files and indexes section.
python cms_lhc.py inspect data/raw/Run2012C_SingleMu_merged.root
python cms_lhc.py extract data/raw/Run2012C_SingleMu_merged.root --max-events 100000
python cms_lhc.py train --max-rows 100000
python cms_lhc.py benchmark --max-rows 100000
pytest -q
\`\`\`

**Validation status:** The extension's offline tests pass, but a downloaded CMS ROOT file has not yet been processed in the authoring environment. Perturbation metrics describe artificial feature corruptions only, not genuine rare physics events or detector anomalies. This is an independent student research prototype, not an official CERN/CMS analysis. See [cms_open_data/README.md](cms_open_data/README.md) for methodology and limitations.
