import numpy as np
import pandas as pd
from cms_lhc import FEATURES, inject_perturbations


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
