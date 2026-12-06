import numpy as np
import pytest
from werkzeug.datastructures import MultiDict

import app as diabetes_app


def valid_values():
    return {
        "Pregnancies": 2,
        "Glucose": 150,
        "BloodPressure": 80,
        "SkinThickness": 30,
        "Insulin": 120,
        "BMI": 32.0,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 45,
    }


def test_form_data_mapping_is_accepted():
    values, error = diabetes_app.validate_payload(MultiDict(valid_values()))

    assert error is None
    assert values["Pregnancies"] == 2.0
    assert values["Age"] == 45.0


def test_payload_rejects_non_finite_values():
    payload = valid_values()
    payload["Glucose"] = float("nan")

    values, error = diabetes_app.validate_payload(payload)

    assert values is None
    assert "Glucose" in error


def test_payload_rejects_age_below_one():
    payload = valid_values()
    payload["Age"] = 0

    values, error = diabetes_app.validate_payload(payload)

    assert values is None
    assert "Age" in error


def test_form_route_returns_prediction(monkeypatch):
    class FakeScaler:
        def transform(self, frame):
            assert list(frame.columns) == list(diabetes_app.FEATURES)
            return frame

    class FakeModel:
        classes_ = [0, 1]

        def predict_proba(self, values):
            return np.array([[0.2, 0.8]])

    monkeypatch.setattr(diabetes_app, "model", FakeModel())
    monkeypatch.setattr(diabetes_app, "scaler", FakeScaler())
    monkeypatch.setattr(diabetes_app, "threshold", 0.35)
    monkeypatch.setattr(diabetes_app, "missing_artifacts", [])

    response = diabetes_app.app.test_client().post(
        "/predict_form",
        data={key: str(value) for key, value in valid_values().items()},
    )

    assert response.status_code == 200
    assert "Oui".encode() in response.data
    assert "risque élevé".encode() in response.data
    assert "80.0%".encode() in response.data


@pytest.mark.parametrize(("probability", "expected"), [(0.8, "Oui"), (0.2, "Non")])
def test_api_returns_yes_or_no(monkeypatch, probability, expected):
    class FakeScaler:
        def transform(self, frame):
            return frame

    class FakeModel:
        classes_ = [0, 1]

        def predict_proba(self, values):
            return np.array([[1 - probability, probability]])

    monkeypatch.setattr(diabetes_app, "model", FakeModel())
    monkeypatch.setattr(diabetes_app, "scaler", FakeScaler())
    monkeypatch.setattr(diabetes_app, "threshold", 0.35)
    monkeypatch.setattr(diabetes_app, "missing_artifacts", [])

    response = diabetes_app.app.test_client().post(
        "/predict",
        json=valid_values(),
    )

    assert response.status_code == 200
    assert response.get_json()["prediction"] == expected


def test_api_rejects_missing_fields():
    response = diabetes_app.app.test_client().post("/predict", json={"Glucose": 120})

    assert response.status_code == 400
    assert "Champs manquants" in response.get_json()["error"]
