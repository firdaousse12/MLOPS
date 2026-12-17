
from contextlib import nullcontext
from importlib import import_module
from unittest.mock import Mock

import pytest

train_module = import_module("app.train")


class FakeModel:
    def __init__(self, **kwargs):
        self.params = kwargs

    def fit(self, X, y):
        return self

    def predict(self, X):
        return [0, 1, 2]

    def get_params(self):
        return self.params


def prepare_mocks(monkeypatch, f1_scores):
    monkeypatch.setattr(
        train_module,
        "load_iris",
        lambda return_X_y: ("X", "y"),
    )

    monkeypatch.setattr(
        train_module,
        "train_test_split",
        lambda *args, **kwargs: (
            "X_train",
            "X_val",
            "y_train",
            "y_val",
        ),
    )

    monkeypatch.setattr(
        train_module,
        "LogisticRegression",
        FakeModel,
    )
    monkeypatch.setattr(
        train_module,
        "RandomForestClassifier",
        FakeModel,
    )

    monkeypatch.setattr(
        train_module,
        "accuracy_score",
        lambda y, predictions: 0.95,
    )

    f1_mock = Mock(side_effect=f1_scores)
    monkeypatch.setattr(train_module, "f1_score", f1_mock)

    monkeypatch.setattr(
        train_module.mlflow,
        "set_tracking_uri",
        Mock(),
    )
    monkeypatch.setattr(
        train_module.mlflow,
        "set_experiment",
        Mock(),
    )
    monkeypatch.setattr(
        train_module.mlflow,
        "start_run",
        lambda **kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        train_module.mlflow,
        "log_param",
        Mock(),
    )
    monkeypatch.setattr(
        train_module.mlflow,
        "log_params",
        Mock(),
    )
    monkeypatch.setattr(
        train_module.mlflow,
        "log_metric",
        Mock(),
    )
    monkeypatch.setattr(
        train_module.mlflow.sklearn,
        "log_model",
        Mock(),
    )


def test_train_selects_and_saves_best_model(monkeypatch):
    prepare_mocks(monkeypatch, [0.91, 0.96])

    dump_mock = Mock()
    monkeypatch.setattr(train_module.joblib, "dump", dump_mock)

    train_module.train()

    assert train_module.mlflow.sklearn.log_model.call_count == 2
    dump_mock.assert_called_once()

    saved_model = dump_mock.call_args[0][0]
    assert isinstance(saved_model, FakeModel)


def test_train_rejects_model_below_threshold(monkeypatch):
    prepare_mocks(monkeypatch, [0.80, 0.85])

    dump_mock = Mock()
    monkeypatch.setattr(train_module.joblib, "dump", dump_mock)

    with pytest.raises(ValueError, match="Model validation failed"):
        train_module.train()

    dump_mock.assert_not_called()
