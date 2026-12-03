import numpy as np
import pytest

from pa.evaluate import K, ece, metrics


def preds(probs, labels, lead=None, games=None):
    n = len(labels)
    return {"probs": np.asarray(probs, float), "label": np.asarray(labels),
            "lead": np.zeros(n, int) if lead is None else np.asarray(lead),
            "game": np.arange(n) % 3 if games is None else np.asarray(games)}


def test_perfect_predictions():
    labels = np.arange(K).repeat(3)
    m = metrics(preds(np.eye(K)[labels], labels), n_boot=50)
    assert m["acc"] == 1 and m["macro_f1"] == 1 and m["nll"] == pytest.approx(0, abs=1e-6)
    assert m["ece"] == pytest.approx(0, abs=1e-9) and m["acc_ci"] == [1.0, 1.0]
    assert np.trace(np.array(m["confusion"])) == len(labels)


def test_uniform_predictions_have_log_k_nll():
    labels = np.arange(K).repeat(2)
    m = metrics(preds(np.full((len(labels), K), 1 / K), labels), ci=False)
    assert m["nll"] == pytest.approx(np.log(K))


def test_missing_class_does_not_crash_macro_f1():
    labels = np.array([0, 0, 1, 1])
    m = metrics(preds(np.eye(K)[labels], labels), n_boot=20)
    assert 0 < m["macro_f1"] < 1  # absent classes count as F1 = 0 in the macro average


def test_lead_curve_buckets():
    labels = np.array([0, 0, 1, 1])
    probs = np.eye(K)[[0, 1, 1, 1]]
    m = metrics(preds(probs, labels, lead=[0, 0, 7, 50]), ci=False)
    assert m["lead"]["0"] == {"acc": 0.5, "n": 2}
    assert m["lead"]["6-10"]["acc"] == 1 and m["lead"][">40"]["n"] == 1


def test_overconfident_wrong_predictions_have_high_ece():
    labels = np.zeros(10, int)
    probs = np.tile(np.eye(K)[1] * 0.99 + 0.01 / K, (10, 1))
    assert ece(probs, labels) > 0.9
