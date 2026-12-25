"""CMS Run2012C SingleMu event-level feature extraction and anomaly research CLI."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "n_muons", "muon_pt_leading", "muon_pt_subleading", "muon_pt_sum", "muon_pt_mean",
    "muon_abs_eta_max", "muon_pt_balance", "n_dimuons", "dimuon_mass_min", "dimuon_mass_max",
    "dimuon_mass_nearest_jpsi", "dimuon_mass_nearest_z", "n_jets", "jet_pt_leading",
    "jet_pt_subleading", "jet_ht", "jet_mass_mean", "met_pt", "met_significance", "met_sum_et",
    "n_primary_vertices", "n_good_primary_vertices", "primary_vertex_z", "primary_vertex_score",
    "n_tracks", "n_isolated_tracks",
]
BRANCHES = [
    "run", "event", "luminosityBlock", "GoodLumisection", "nTrk", "nIsoTrack", "nMuon",
    "Muon_pt", "Muon_eta", "nDimu", "Dimu_mass", "nJet", "Jet_pt", "Jet_mass",
    "MET_pt", "MET_significance", "MET_sumEt", "PV_npvs", "PV_npvsGood", "PV_z", "PV_score",
]


def _flat(x, fill=np.nan):
    import awkward as ak
    return np.asarray(ak.to_numpy(ak.fill_none(x, fill)), dtype=float)


def _jagged(x, op):
    import awkward as ak
    if op == "count": return np.asarray(ak.to_numpy(ak.num(x, axis=1)), dtype=float)
    if op == "sum": return _flat(ak.sum(x, axis=1), 0.0)
    if op == "mean": return _flat(ak.mean(x, axis=1, mask_identity=True))
    if op == "min": return _flat(ak.min(x, axis=1, mask_identity=True))
    if op == "max": return _flat(ak.max(x, axis=1, mask_identity=True))
    raise ValueError(op)


def _scalar(batch, key, n, default=np.nan):
    if key not in batch: return np.full(n, default, dtype=float)
    return _flat(batch[key])


def _ordered(x, pos):
    import awkward as ak
    return _flat(ak.pad_none(ak.sort(x, axis=1, ascending=False), pos + 1, axis=1)[:, pos])


def build_features(batch):
    """Build event-level observables from published CMS Run-1 branch names."""
    if "Muon_pt" not in batch: raise ValueError("Required branch Muon_pt is missing")
    n = len(batch["Muon_pt"]); mu = batch["Muon_pt"]
    nmu = _scalar(batch, "nMuon", n); nmu = np.where(np.isfinite(nmu), nmu, _jagged(mu, "count"))
    lead, sub = _ordered(mu, 0), _ordered(mu, 1)
    if "Muon_eta" in batch:
        eta_max = _jagged(abs(batch["Muon_eta"]), "max")
    else: eta_max = np.full(n, np.nan)
    if "Dimu_mass" in batch:
        dm = batch["Dimu_mass"]; nd = _scalar(batch, "nDimu", n); nd = np.where(np.isfinite(nd), nd, _jagged(dm, "count"))
        dm_min, dm_max, dm_mean = _jagged(dm, "min"), _jagged(dm, "max"), _jagged(dm, "mean")
        import awkward as ak
        jpsi = _flat(ak.min(abs(dm - 3.0969), axis=1, mask_identity=True))
        zmass = _flat(ak.min(abs(dm - 91.1876), axis=1, mask_identity=True))
    else:
        nd = np.zeros(n); dm_min = dm_max = dm_mean = jpsi = zmass = np.full(n, np.nan)
    if "Jet_pt" in batch:
        jet = batch["Jet_pt"]; nj = _scalar(batch, "nJet", n); nj = np.where(np.isfinite(nj), nj, _jagged(jet, "count"))
        jl, js, ht = _ordered(jet, 0), _ordered(jet, 1), _jagged(jet, "sum")
        jm = _jagged(batch["Jet_mass"], "mean") if "Jet_mass" in batch else np.full(n, np.nan)
    else: nj = np.zeros(n); jl = js = jm = np.full(n, np.nan); ht = np.zeros(n)
    balance = np.divide(lead-sub, lead+sub, out=np.full(n, np.nan), where=np.isfinite(lead+sub)&((lead+sub)>0))
    frame = pd.DataFrame({
        "run": _scalar(batch,"run",n), "luminosity_block": _scalar(batch,"luminosityBlock",n),
        "event": _scalar(batch,"event",n), "good_lumisection": _scalar(batch,"GoodLumisection",n,1).astype(bool),
        "n_muons": nmu, "muon_pt_leading": lead, "muon_pt_subleading": sub, "muon_pt_sum": _jagged(mu,"sum"),
        "muon_pt_mean": _jagged(mu,"mean"), "muon_abs_eta_max": eta_max, "muon_pt_balance": balance,
        "n_dimuons": nd, "dimuon_mass_min": dm_min, "dimuon_mass_max": dm_max, "dimuon_mass_mean": dm_mean,
        "dimuon_mass_nearest_jpsi": jpsi, "dimuon_mass_nearest_z": zmass, "n_jets": nj,
        "jet_pt_leading": jl, "jet_pt_subleading": js, "jet_ht": ht, "jet_mass_mean": jm,
        "met_pt": _scalar(batch,"MET_pt",n), "met_significance": _scalar(batch,"MET_significance",n),
        "met_sum_et": _scalar(batch,"MET_sumEt",n), "n_primary_vertices": _scalar(batch,"PV_npvs",n),
        "n_good_primary_vertices": _scalar(batch,"PV_npvsGood",n), "primary_vertex_z": _scalar(batch,"PV_z",n),
        "primary_vertex_score": _scalar(batch,"PV_score",n), "n_tracks": _scalar(batch,"nTrk",n),
        "n_isolated_tracks": _scalar(batch,"nIsoTrack",n),
    })
    for col in FEATURES: frame[col] = pd.to_numeric(frame[col], errors="coerce").replace([np.inf,-np.inf],np.nan)
    return frame


def inspect_root(path, tree_name=None):
    import uproot
    with uproot.open(path) as f:
        trees = [(k, v) for k,v in f.items() if getattr(v,"classname","") == "TTree"]
        if tree_name: tree = f[tree_name]
        else:
            candidates = [(k,t) for k,t in trees if "Muon_pt" in t.keys() and "run" in t.keys()]
            if not candidates: raise ValueError("Could not find a TTree with Muon_pt and run branches")
            tree = candidates[0][1]
        return {"file":str(path),"tree":tree.name,"entries":int(tree.num_entries),"branches":list(tree.keys())}


def extract_root(paths, output, tree_name=None, step_size="100 MB", max_events=None, good_lumi=False):
    import uproot, pyarrow as pa, pyarrow.parquet as pq
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); writer=None; total=0
    for path in paths:
        with uproot.open(path) as f:
            if tree_name: tree=f[tree_name]
            else:
                found=[t for _,t in f.items() if getattr(t,"classname","")=="TTree" and "Muon_pt" in t.keys() and "run" in t.keys()]
                if not found: raise ValueError(f"{path}: no CMS event TTree found")
                tree=found[0]
            available=set(tree.keys()); expressions=[b for b in BRANCHES if b in available]
            if "Muon_pt" not in expressions: raise ValueError("CMS Muon_pt branch absent")
            if good_lumi and "GoodLumisection" not in available: raise ValueError("GoodLumisection branch absent")
            for arrays in tree.iterate(expressions=expressions,step_size=step_size,library="ak",how=dict):
                frame=build_features(arrays)
                if good_lumi: frame=frame[frame.good_lumisection].reset_index(drop=True)
                if max_events is not None: frame=frame.iloc[:max(0,max_events-total)]
                if frame.empty: continue
                table=pa.Table.from_pandas(frame,preserve_index=False)
                if writer is None: writer=pq.ParquetWriter(output,table.schema,compression="zstd")
                writer.write_table(table); total+=len(frame); print(f"Extracted {total:,} events",flush=True)
                if max_events is not None and total>=max_events: break
        if max_events is not None and total>=max_events: break
    if writer: writer.close()
    if total==0: raise ValueError("No events extracted")
    return total


def read_sample(path, max_rows=100000):
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(path); frames=[]; n=0
    for batch in pf.iter_batches(batch_size=25000):
        f=batch.to_pandas(); f=f.iloc[:max(0,max_rows-n)] if max_rows else f
        if len(f): frames.append(f); n+=len(f)
        if max_rows and n>=max_rows: break
    if not frames: raise ValueError("No rows in Parquet file")
    return pd.concat(frames,ignore_index=True)


def fit_models(frame, contamination=.01, seed=42):
    # Both sklearn detectors require contamination in (0, 0.5].
    if isinstance(contamination, (bool, np.bool_)) or not isinstance(contamination, (int, float, np.integer, np.floating)):
        raise ValueError("contamination must be a finite number in the interval (0, 0.5]")
    try:
        contamination = float(contamination)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("contamination must be a finite number in the interval (0, 0.5]") from exc
    if not np.isfinite(contamination) or not 0 < contamination <= 0.5:
        raise ValueError("contamination must be a finite number in the interval (0, 0.5]")
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler
    x=frame[FEATURES].replace([np.inf,-np.inf],np.nan); split=max(50,int(len(x)*.8)); split=min(split,len(x)-20)
    if len(x)<100: raise ValueError("Need at least 100 events to train detectors")
    base=[("isolation_forest",IsolationForest(n_estimators=300,contamination=contamination,n_jobs=-1,random_state=seed)),
          ("local_outlier_factor",LocalOutlierFactor(n_neighbors=25,contamination=contamination,novelty=True,n_jobs=-1))]
    pipelines={}; xtrain=x.iloc[:split]
    for name,detector in base:
        pipe=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),RobustScaler(quantile_range=(10,90)),detector)
        pipe.fit(xtrain); pipelines[name]=pipe
    return pipelines,split


def inject_perturbations(reference, fraction=.2, shift_iqr=8, seed=42):
    rng=np.random.default_rng(seed); x=reference[FEATURES].replace([np.inf,-np.inf],np.nan).copy()
    if len(x)<20: raise ValueError("Need at least 20 held-out events")
    n=max(5,int(len(x)*fraction)); idx=rng.choice(len(x),min(n,len(x)),replace=False); altered=x.iloc[idx].copy().reset_index(drop=True)
    ncols=max(1,int(len(FEATURES)*.2)); cols=rng.choice(FEATURES,ncols,replace=False)
    for col in cols:
        v=x[col].dropna().to_numpy()
        if len(v)<2: continue
        q1,q3=np.quantile(v,[.25,.75]); spread=max(float(q3-q1),float(np.std(v))*.05,1e-6)
        altered[col]=altered[col].fillna(float(np.median(v)))+rng.choice([-1,1],len(altered))*shift_iqr*spread
    return pd.concat([x.reset_index(drop=True),altered],ignore_index=True),np.r_[np.zeros(len(x),int),np.ones(len(altered),int)]


def benchmark(frame, contamination=.01, seed=42):
    from sklearn.metrics import roc_auc_score, average_precision_score
    models,split=fit_models(frame,contamination,seed); test=frame.iloc[split:].reset_index(drop=True)
    x,y=inject_perturbations(test,seed=seed); matrix=x[FEATURES].replace([np.inf,-np.inf],np.nan); report={}
    for name,model in models.items():
        score=-model.score_samples(matrix); order=np.argsort(score)[::-1]; k=max(1,int(y.sum()))
        report[name]={"roc_auc_injected_perturbations":float(roc_auc_score(y,score)),"average_precision_injected_perturbations":float(average_precision_score(y,score)),"precision_at_k_injected_perturbations":float(y[order[:k]].mean())}
    return {"type":"controlled feature-perturbation stress test","warning":"Injected perturbations are artificial corruptions, not labels for genuine rare physics processes or detector anomalies.","models":report}



def fit_reference(frame):
    """Robust training-only feature reference for transparent event diagnostics."""
    x = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    reference = {}
    for column in FEATURES:
        values = x[column].dropna().to_numpy(dtype=float)
        if not len(values):
            reference[column] = {"median": 0.0, "mad": 1.0}
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        reference[column] = {"median": median, "mad": max(1.4826 * mad, 1e-9)}
    return reference


def score_frame(frame, models):
    """Return unsupervised anomaly scores and threshold flags for each detector."""
    x = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    metadata = [c for c in ("run", "luminosity_block", "event", "good_lumisection") if c in frame]
    scored = frame[metadata].copy()
    for name, model in models.items():
        scored[f"{name}_score"] = -model.score_samples(x)
        scored[f"{name}_flag"] = model.predict(x) == -1
    return scored


def explain_event(row, reference, top_k=5):
    """Rank unusual feature deviations; this is diagnostic evidence, not SHAP."""
    evidence = []
    for column, stats in reference.items():
        value = row.get(column)
        if pd.isna(value):
            continue
        z = (float(value) - stats["median"]) / stats["mad"]
        evidence.append({
            "feature": column,
            "value": float(value),
            "robust_deviation": abs(z),
            "direction": "above" if z >= 0 else "below",
        })
    return sorted(evidence, key=lambda item: item["robust_deviation"], reverse=True)[:top_k]


def main():
    p=argparse.ArgumentParser(description="CMS Run2012C SingleMu event anomaly research")
    s=p.add_subparsers(dest="cmd",required=True)
    i=s.add_parser("inspect"); i.add_argument("root_file"); i.add_argument("--tree")
    e=s.add_parser("extract"); e.add_argument("root_files",nargs="+"); e.add_argument("--tree"); e.add_argument("--step-size",default="100 MB"); e.add_argument("--max-events",type=int,default=100000); e.add_argument("--good-lumi",action="store_true"); e.add_argument("--output",default="data/processed/cms_run2012c.parquet")
    t=s.add_parser("train"); t.add_argument("--input",default="data/processed/cms_run2012c.parquet"); t.add_argument("--max-rows",type=int,default=100000); t.add_argument("--output",default="artifacts/cms_run2012c")
    q=s.add_parser("score"); q.add_argument("--input",default="data/processed/cms_run2012c.parquet"); q.add_argument("--max-rows",type=int,default=100000); q.add_argument("--model-dir",default="artifacts/cms_run2012c"); q.add_argument("--top-events",type=int,default=100); q.add_argument("--output",default="results/cms_run2012c_scored.csv")
    b=s.add_parser("benchmark"); b.add_argument("--input",default="data/processed/cms_run2012c.parquet"); b.add_argument("--max-rows",type=int,default=100000); b.add_argument("--output",default="results/perturbation_benchmark.json")
    a=p.parse_args()
    if a.cmd=="inspect": print(json.dumps(inspect_root(a.root_file,a.tree),indent=2))
    elif a.cmd=="extract": print(f"Wrote {extract_root(a.root_files,a.output,a.tree,a.step_size,a.max_events,a.good_lumi):,} rows to {a.output}")
    elif a.cmd=="train":
        import joblib
        frame=read_sample(a.input,a.max_rows); models,split=fit_models(frame); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
        for name,model in models.items(): joblib.dump(model,out/f"{name}.joblib")
        reference=fit_reference(frame.iloc[:split])
        (out/"feature_reference.json").write_text(json.dumps(reference,indent=2))
        (out/"metadata.json").write_text(json.dumps({"features":FEATURES,"train_rows":split,"holdout_rows":len(frame)-split,"contamination":.01,"seed":42},indent=2))
        holdout=frame.iloc[split:].reset_index(drop=True)
        holdout_scores=score_frame(holdout,models)
        pd.concat([holdout.reset_index(drop=True),holdout_scores.drop(columns=[c for c in ("run","luminosity_block","event","good_lumisection") if c in holdout_scores])],axis=1).to_csv(out/"holdout_scores.csv",index=False)
        print(f"Trained two unsupervised detectors on {split:,} events; exported {len(holdout):,} holdout scores. No physics truth labels used.")
    elif a.cmd=="score":
        import joblib
        frame=read_sample(a.input,a.max_rows); model_dir=Path(a.model_dir)
        models={name:joblib.load(model_dir/f"{name}.joblib") for name in ("isolation_forest","local_outlier_factor")}
        reference=json.loads((model_dir/"feature_reference.json").read_text())
        scores=score_frame(frame,models)
        scored=pd.concat([frame.reset_index(drop=True),scores.drop(columns=[c for c in ("run","luminosity_block","event","good_lumisection") if c in scores])],axis=1)
        output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True); scored.to_csv(output,index=False)
        ranked=scored.sort_values("isolation_forest_score",ascending=False).head(a.top_events)
        explanations=[]
        for idx,row in ranked.iterrows():
            explanations.append({"row_index":int(idx),"run":row.get("run"),"luminosity_block":row.get("luminosity_block"),"event":row.get("event"),"isolation_forest_score":float(row["isolation_forest_score"]),"evidence":explain_event(row,reference,top_k=5)})
        output.with_suffix(".top_events.json").write_text(json.dumps(explanations,indent=2,allow_nan=True))
        print(f"Wrote {len(scored):,} scored events to {output}; event evidence is robust feature deviation, not SHAP.")
    elif a.cmd=="benchmark":
        frame=read_sample(a.input,a.max_rows); result=benchmark(frame); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))

if __name__=="__main__": main()
