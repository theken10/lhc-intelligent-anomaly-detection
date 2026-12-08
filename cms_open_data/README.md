# CMS Open Data: Real-ntuple anomaly research extension

This extension targets the CMS Open Data Portal's **Run2012C_SingleMu Run-1 NanoAOD-like research ntuple**, record [cms-31133](https://opendata.cern.ch/record/cms-31133). The portal lists 85,731,835 events, 157 ROOT files and 206 MiB. This is a Run-1 research-level ntuple, not the standard Run-2/Run-3 NanoAOD format.

## Modular research implementation

The complete modular source package is stored in [cms-open-data-research-source.tar.xz](cms-open-data-research-source.tar.xz). Extract it inside this directory before installing:

```bash
cd cms_open_data
tar -xJf cms-open-data-research-source.tar.xz
pip install -e ".[root,test]"
```

The package provides:
- ROOT TTree discovery and chunked Uproot/Awkward ingestion.
- CMS-schema-aware event features from muon, dimuon, jet, MET, primary-vertex and track branches.
- Run/lumisection/event identifiers retained as metadata and excluded from model input.
- Optional good-lumisection filtering, data-quality audits and Parquet export.
- Isolation Forest and novelty Local Outlier Factor pipelines with median imputation and robust scaling.
- Per-event evidence from robust feature deviations (diagnostic evidence, not SHAP or causal attribution).
- Controlled feature-perturbation benchmarking with ROC-AUC, average precision and precision@k.
- Offline unit tests plus synthetic ROOT TTree integration tests.

## Workflow

Download ROOT file(s) from the CERN record's **Files and indexes** section into `data/raw/`. The merged file is named `Run2012C_SingleMu_merged.root`.

```bash
cms-lhc inspect data/raw/Run2012C_SingleMu_merged.root
cms-lhc extract data/raw/Run2012C_SingleMu_merged.root --max-events 100000
cms-lhc train --input data/processed/cms_run2012c_features.parquet --max-rows 100000
cms-lhc score --input data/processed/cms_run2012c_features.parquet --max-rows 100000
cms-lhc benchmark --input data/processed/cms_run2012c_features.parquet --max-rows 100000
pytest -q
```

## Research limitations and validation status

The current authoring environment could not download/process the CMS ROOT file. A downloaded CMS file has **not** yet been validated end-to-end. Synthetic ROOT fixtures in tests validate the reader implementation, not the external dataset's actual branch compatibility.

Unsupervised scores are ranking signals, not calibrated probabilities or evidence of new physics. Artificial perturbation metrics only measure detection of injected feature corruptions, not genuine rare processes or detector pathologies. Full CMS physics selections, trigger-efficiency corrections, luminosity normalisation, background subtraction and systematic uncertainties require domain-specific validation.

This is an independent student research prototype. CERN/CMS do not endorse its analysis or conclusions.
