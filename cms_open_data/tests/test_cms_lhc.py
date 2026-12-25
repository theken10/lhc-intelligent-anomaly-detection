from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cms_lhc import (
    FEATURES,
    build_features,
    extract_root,
    inject_perturbations,
    inspect_root,
)


@pytest.mark.parametrize("contamination", [0, -0.1, 0.6, float("nan"), float("inf"), True, "0.1", None, 10**1000])
def test_fit_models_rejects_invalid_contamination(contamination):
    from cms_lhc import fit_models

    frame = pd.DataFrame(columns=FEATURES)
    with pytest.raises(ValueError, match=r"contamination must be a finite number"):
        fit_models(frame, contamination=contamination)


def test_perturbations_are_repeatable_and_labelled():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    first, labels1 = inject_perturbations(frame, seed=42)
    second, labels2 = inject_perturbations(frame, seed=42)
    assert first.equals(second)
    assert np.array_equal(labels1, labels2)
    assert labels1.sum() > 0
    assert len(labels1) == len(first)


def test_identifiers_are_not_model_features():
    assert "event" not in FEATURES
    assert "run" not in FEATURES
    assert "muon_pt_leading" in FEATURES
    assert "dimuon_mass_nearest_z" in FEATURES


def test_feature_engineering_handles_empty_particle_collections():
    ak = pytest.importorskip("awkward")
    arrays = {
        "run": np.array([203777, 203777]),
        "luminosityBlock": np.array([10, 11]),
        "event": np.array([1001, 1002]),
        "GoodLumisection": np.array([True, False]),
        "nMuon": np.array([2, 0]),
        "Muon_pt": ak.Array([[45.0, 20.0], []]),
        "Muon_eta": ak.Array([[0.2, -1.1], []]),
        "nDimu": np.array([1, 0]),
        "Dimu_mass": ak.Array([[91.0], []]),
        "nJet": np.array([1, 0]),
        "Jet_pt": ak.Array([[80.0], []]),
        "Jet_mass": ak.Array([[10.0], []]),
    }
    frame = build_features(arrays)
    assert frame.loc[0, "muon_pt_leading"] == 45.0
    assert frame.loc[0, "jet_ht"] == 80.0
    assert frame.loc[1, "n_muons"] == 0
    assert np.isnan(frame.loc[1, "muon_pt_leading"])


def test_root_ingestion_and_parquet_export(tmp_path):
    ak = pytest.importorskip("awkward")
    uproot = pytest.importorskip("uproot")
    pq = pytest.importorskip("pyarrow.parquet")

    root_path = tmp_path / "cms-shaped.root"
    with uproot.recreate(root_path) as root_file:
        tree = root_file.mktree(
            "Events",
            {
                "run": "int32",
                "event": "int64",
                "luminosityBlock": "int32",
                "GoodLumisection": "bool",
                "nMuon": "int32",
                "Muon_pt": "var * float32",
                "Muon_eta": "var * float32",
                "nDimu": "int32",
                "Dimu_mass": "var * float32",
                "nJet": "int32",
                "Jet_pt": "var * float32",
                "Jet_mass": "var * float32",
                "MET_pt": "float32",
                "MET_significance": "float32",
                "MET_sumEt": "float32",
                "PV_npvs": "int32",
                "PV_npvsGood": "int32",
                "PV_z": "float32",
                "PV_score": "float32",
                "nTrk": "int32",
                "nIsoTrack": "int32",
            },
        )
        n = 36
        tree.extend(
            {
                "run": np.full(n, 203777, dtype=np.int32),
                "event": np.arange(1000, 1000 + n, dtype=np.int64),
                "luminosityBlock": np.arange(n, dtype=np.int32),
                "GoodLumisection": np.arange(n) % 3 != 0,
                "nMuon": np.full(n, 2, dtype=np.int32),
                "Muon_pt": ak.Array([[45.0 + i * 0.1, 20.0] for i in range(n)]),
                "Muon_eta": ak.Array([[0.2, -1.1] for _ in range(n)]),
                "nDimu": np.ones(n, dtype=np.int32),
                "Dimu_mass": ak.Array([[91.0 + (i % 5) * 0.01] for i in range(n)]),
                "nJet": np.full(n, 2, dtype=np.int32),
                "Jet_pt": ak.Array([[80.0, 30.0] for _ in range(n)]),
                "Jet_mass": ak.Array([[10.0, 7.0] for _ in range(n)]),
                "MET_pt": np.full(n, 30.0, dtype=np.float32),
                "MET_significance": np.full(n, 4.0, dtype=np.float32),
                "MET_sumEt": np.full(n, 200.0, dtype=np.float32),
                "PV_npvs": np.full(n, 20, dtype=np.int32),
                "PV_npvsGood": np.full(n, 18, dtype=np.int32),
                "PV_z": np.full(n, 0.3, dtype=np.float32),
                "PV_score": np.full(n, 1200.0, dtype=np.float32),
                "nTrk": np.full(n, 120, dtype=np.int32),
                "nIsoTrack": np.full(n, 3, dtype=np.int32),
            }
        )

    metadata = inspect_root(root_path)
    assert metadata["entries"] == 36
    assert metadata["tree"] == "Events"

    output = tmp_path / "features" / "events.parquet"
    count = extract_root([str(root_path)], output, step_size=9, max_events=25)
    assert count == 25
    frame = pq.read_table(output).to_pandas()
    assert len(frame) == 25
    assert frame.loc[0, "muon_pt_leading"] == pytest.approx(45.0)
    assert frame.loc[0, "jet_ht"] == pytest.approx(110.0)


def test_model_training_scoring_and_event_evidence():
    from cms_lhc import explain_event, fit_models, fit_reference, score_frame

    rng = np.random.default_rng(2027)
    frame = pd.DataFrame(
        rng.normal(size=(180, len(FEATURES))),
        columns=FEATURES,
    )
    frame["event"] = np.arange(5000, 5180)
    frame["run"] = 203777
    models, split = fit_models(frame, seed=17)
    reference = fit_reference(frame.iloc[:split])
    scored = score_frame(frame.iloc[split:].reset_index(drop=True), models)

    assert len(scored) == len(frame) - split
    assert {"isolation_forest_score", "isolation_forest_flag",
            "local_outlier_factor_score", "local_outlier_factor_flag"} <= set(scored.columns)
    evidence = explain_event(frame.iloc[split], reference, top_k=5)
    assert 1 <= len(evidence) <= 5
    assert all("robust_deviation" in item and item["robust_deviation"] >= 0 for item in evidence)


def test_training_scoring_and_benchmark_cli_end_to_end(tmp_path, monkeypatch):
    import json
    import sys
    from cms_lhc import main

    rng = np.random.default_rng(20261208)
    frame = pd.DataFrame(
        rng.normal(size=(220, len(FEATURES))),
        columns=FEATURES,
    )
    frame["run"] = 203777
    frame["luminosity_block"] = np.arange(len(frame))
    frame["event"] = np.arange(9000, 9000 + len(frame))
    frame["good_lumisection"] = True
    input_path = tmp_path / "features.parquet"
    frame.to_parquet(input_path, index=False)
    model_dir = tmp_path / "artifacts" / "models"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv",
        ["cms_lhc.py", "train", "--input", str(input_path),
         "--max-rows", "220", "--output", str(model_dir)],
    )
    main()
    assert (model_dir / "isolation_forest.joblib").exists()
    assert (model_dir / "local_outlier_factor.joblib").exists()
    assert (model_dir / "feature_reference.json").exists()
    assert (model_dir / "holdout_scores.csv").exists()

    score_path = tmp_path / "results" / "scored.csv"
    monkeypatch.setattr(
        sys, "argv",
        ["cms_lhc.py", "score", "--input", str(input_path),
         "--max-rows", "220", "--model-dir", str(model_dir),
         "--output", str(score_path), "--top-events", "8"],
    )
    main()
    assert score_path.exists()
    scored = pd.read_csv(score_path)
    assert len(scored) == len(frame)
    assert {"isolation_forest_score", "local_outlier_factor_score"} <= set(scored.columns)
    evidence_path = score_path.with_suffix(".top_events.json")
    evidence = json.loads(evidence_path.read_text())
    assert len(evidence) == 8
    assert all("evidence" in event for event in evidence)

    report_path = tmp_path / "results" / "benchmark.json"
    monkeypatch.setattr(
        sys, "argv",
        ["cms_lhc.py", "benchmark", "--input", str(input_path),
         "--max-rows", "220", "--output", str(report_path)],
    )
    main()
    report = json.loads(report_path.read_text())
    assert report["type"] == "controlled feature-perturbation stress test"
    assert {"isolation_forest", "local_outlier_factor"} <= set(report["models"])
