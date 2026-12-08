# CMS Open Data: Run2012C SingleMu anomaly research

This student research extension targets the CMS Open Data Portal's **Run2012C_SingleMu Run-1 NanoAOD-like research ntuple**, record [cms-31133](https://opendata.cern.ch/record/cms-31133). The portal lists 85,731,835 events, 157 ROOT files and 206 MiB. This is a Run-1 research-level ntuple, not the standard Run-2/Run-3 NanoAOD format.

## Implemented workflow

- ROOT TTree discovery and chunked event extraction using Uproot/Awkward.
- CMS-schema-aware event features from muon, dimuon, jet, MET, primary-vertex and track branches.
- Run/lumisection/event identifiers retained as metadata and excluded from model input.
- Optional good-lumisection filtering and Parquet output.
- Isolation Forest and novelty Local Outlier Factor anomaly-ranking models.
- Reproducible controlled-feature-perturbation benchmarks (ROC-AUC, average precision and precision@k).

## Setup

Python 3.10+:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download `Run2012C_SingleMu_merged.root` from the CERN record's **Files and indexes** section into `data/raw/`.

```bash
python cms_lhc.py inspect data/raw/Run2012C_SingleMu_merged.root
python cms_lhc.py extract data/raw/Run2012C_SingleMu_merged.root --max-events 100000
python cms_lhc.py train --input data/processed/cms_run2012c.parquet --max-rows 100000
python cms_lhc.py score --input data/processed/cms_run2012c.parquet --max-rows 100000
python cms_lhc.py benchmark --input data/processed/cms_run2012c.parquet --max-rows 100000
pytest -q
```

## Scientific interpretation and limitations

- J/psi and Z mass distances are reference-distance features only, not resonance measurements.
- Isolation Forest/LOF outputs are unsupervised ranking scores, not calibrated probabilities.
- Controlled perturbation metrics describe artificial feature corruptions only; they are not labels for genuine rare physics events or detector anomalies.
- Full CMS object selection, trigger-efficiency corrections, luminosity normalisation, background subtraction and systematic uncertainties are outside this prototype's scope.
- **A downloaded CMS ROOT file has not yet been processed in the authoring environment.** Synthetic test inputs validate feature logic, not the real file's complete branch compatibility.

This is an independent student research prototype. It is not an official CERN/CMS analysis or trigger implementation; CERN/CMS do not endorse its conclusions.
