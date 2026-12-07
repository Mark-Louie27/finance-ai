import numpy as np
import pandas as pd

import modeling


class _IdentityScaler:
    def transform(self, values):
        return np.asarray(values)


class _ProbabilityModel:
    def __init__(self, offset=0.0):
        self.offset = offset

    def predict_proba(self, values):
        x = np.asarray(values)[:, 0]
        p1 = np.clip(0.2 + 0.6 * (1 / (1 + np.exp(-x))) + self.offset, 1e-4, 1 - 1e-4)
        return np.column_stack([1 - p1, p1])


def test_oof_stack_builds_meta_model_from_multiple_chronological_folds(monkeypatch):
    fit_calls = []

    def fake_fit_base_models(X, y):
        fit_calls.append((int(X.index.max()), len(X)))
        return {
            "lgbm": _ProbabilityModel(0.0),
            "rf": _ProbabilityModel(-0.03),
            "logreg": _ProbabilityModel(0.03),
        }, _IdentityScaler()

    monkeypatch.setattr(modeling, "_fit_base_models", fake_fit_base_models)

    n = 400
    X = pd.DataFrame({"feature": np.linspace(-2, 2, n)}, index=np.arange(n))
    y = pd.Series((np.arange(n) % 2).astype(int), index=X.index)
    offsets = np.ones(n, dtype=int)

    meta = modeling._oof_stack(X, y, offsets, ["feature"])

    assert len(fit_calls) >= 2
    assert hasattr(meta, "predict_proba")
    predictions = meta.predict_proba(np.array([[0.1, 0.2, 0.3], [0.8, 0.7, 0.6]]))
    assert predictions.shape == (2, 2)
    np.testing.assert_allclose(predictions.sum(axis=1), [1.0, 1.0])
