# CMS Open Data: Real-ntuple anomaly research extension

This extension targets the CMS Open Data Portal's **Run2012C_SingleMu Run-1 NanoAOD-like research ntuple**, record [cms-31133](https://opendata.cern.ch/record/cms-31133). The portal lists 85,731,835 events, 157 ROOT files and 206 MiB. This is a Run-1 research-level ntuple, not the standard Run-2/Run-3 NanoAOD format.

## Capabilities

- Chunked ROOT TTree ingestion with Uproot/Awkward.
- Event features from published muon, dimuon, jet, MET, primary-vertex and track branches.
- Run/event IDs retained as metadata, excluded from model features.
- Optional GoodLumisection filtering and Parquet output.
- Isolation Forest + novelty Local Outlier Factor with median imputation and robust scaling.
- Controlled feature-perturbation benchmark (ROC-AUC, average precision, precision@k).
- No physics truth labels are assumed. Perturbation metrics only test detection of artificial corruptions.

## Setup

Python 3.10+:

    pip install -r requirements.txt

Download ROOT file(s) from the CERN record's **Files and indexes** section into data/raw/.

    python cms_lhc.py inspect data/raw/Run2012C_SingleMu_merged.root
    python cms_lhc.py extract data/raw/Run2012C_SingleMu_merged.root --max-events 100000
    python cms_lhc.py train --max-rows 100000
    python cms_lhc.py benchmark --max-rows 100000

## Data and method notes

The CMS record describes this as a Run-1 NanoAOD-like research ntuple derived directly from AOD, with 85.7M events in 157 files. Its published branch documentation defines Muon_pt, Dimu_mass, Jet_pt, MET_pt, PV_npvs, GoodLumisection and associated observables. See the [variable documentation](https://opendata.cern.ch/eos/opendata/cms/dataset-semantics/derived-data/NanoAODRun1/31133/Run2012C_SingleMu_doc.html).

J/psi and Z mass distances are reference-distance features only, not a resonance measurement. This project does not yet implement full CMS object selection, trigger-efficiency corrections, luminosity normalisation, background subtraction or systematic uncertainties. Isolation Forest/LOF scores are rankings, not calibrated probabilities. Controlled perturbations are not physics-truth labels.

**Validation status:** A downloaded CMS ROOT file has not yet been processed in the authoring environment. Run inspect and the 100k-event extraction smoke test before claiming real-data validation. This is an independent student research prototype; CERN/CMS do not endorse its results.
