import math
import os
import pickle
from collections.abc import Mapping

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request


app = Flask(__name__)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "diabetes_model_xgb.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "seuil_xgb.pkl")

FEATURES = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)
INTEGER_FEATURES = {"Pregnancies", "Age"}


class ArtifactsUnavailable(RuntimeError):
    """Raised when the model files needed for inference are unavailable."""


def load_artifacts():
    paths = (MODEL_PATH, SCALER_PATH, THRESHOLD_PATH)
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        return None, None, None, missing

    try:
        loaded_model = joblib.load(MODEL_PATH)
        loaded_scaler = joblib.load(SCALER_PATH)
        loaded_threshold = np.asarray(joblib.load(THRESHOLD_PATH))
        if loaded_threshold.size != 1:
            raise ValueError("Le seuil doit contenir une seule valeur.")
        loaded_threshold = float(loaded_threshold.reshape(-1)[0])
    except (
        OSError,
        ValueError,
        TypeError,
        EOFError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
    ) as exc:
        raise RuntimeError("Impossible de charger les fichiers du modèle.") from exc

    if not math.isfinite(loaded_threshold) or not 0 <= loaded_threshold <= 1:
        raise ValueError("Le seuil de décision doit être compris entre 0 et 1.")

    return loaded_model, loaded_scaler, loaded_threshold, []


model, scaler, threshold, missing_artifacts = load_artifacts()


def validate_payload(payload):
    if not isinstance(payload, Mapping):
        return None, "Le corps de la requête doit contenir un objet avec les huit champs requis."

    missing = [feature for feature in FEATURES if feature not in payload]
    if missing:
        return None, f"Champs manquants : {', '.join(missing)}."

    values = {}
    for feature in FEATURES:
        raw_value = payload[feature]
        if isinstance(raw_value, bool):
            return None, f"Le champ « {feature} » doit être un nombre."

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            return None, f"Le champ « {feature} » doit être un nombre."

        if not math.isfinite(value) or value < 0:
            return None, f"Le champ « {feature} » doit être un nombre positif ou nul."
        if feature in INTEGER_FEATURES and not value.is_integer():
            return None, f"Le champ « {feature} » doit être un nombre entier."
        if feature == "Age" and value < 1:
            return None, "Le champ « Age » doit être supérieur ou égal à 1."
        values[feature] = value

    return values, None


def predict_probability(values):
    if model is None or scaler is None or threshold is None:
        missing = ", ".join(os.path.basename(path) for path in missing_artifacts)
        raise ArtifactsUnavailable(f"Fichiers du modèle manquants : {missing}.")

    frame = pd.DataFrame([values], columns=FEATURES)
    scaled_values = scaler.transform(frame)

    classes = list(getattr(model, "classes_", (0, 1)))
    if 1 not in classes:
        raise RuntimeError("Le modèle ne fournit pas de probabilité pour la classe positive.")

    probability = float(model.predict_proba(scaled_values)[0, classes.index(1)])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError("Le modèle a renvoyé une probabilité invalide.")
    return probability


def render_form(status=200, **context):
    if "threshold" not in context:
        context["threshold"] = threshold
    return render_template("index.html", **context), status


@app.route("/", methods=["GET"])
def index():
    return render_form()


@app.route("/predict_form", methods=["POST"])
def predict_form():
    values, error = validate_payload(request.form)
    if error:
        return render_form(400, error=error, form_data=request.form)

    try:
        probability = predict_probability(values)
    except ArtifactsUnavailable as exc:
        return render_form(503, error=str(exc), form_data=values)
    except Exception:
        app.logger.exception("Échec de la prédiction depuis le formulaire.")
        return render_form(
            500,
            error="La prédiction n’a pas pu être calculée. Consultez les journaux du serveur.",
            form_data=values,
        )

    is_high_risk = probability >= threshold
    return render_form(
        prediction="Oui" if is_high_risk else "Non",
        probability=f"{probability:.1%}",
        form_data=values,
        is_high_risk=is_high_risk,
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    values, error = validate_payload(payload)
    if error:
        return jsonify({"error": error}), 400

    try:
        probability = predict_probability(values)
    except ArtifactsUnavailable as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Échec de la prédiction via l’API.")
        return jsonify({"error": "La prédiction n’a pas pu être calculée."}), 500

    high_risk = probability >= threshold
    return jsonify(
        {
            "probability": round(probability, 4),
            "threshold": threshold,
            "prediction": "Oui" if high_risk else "Non",
            "risk_level": "élevé" if high_risk else "faible",
        }
    )


@app.route("/health", methods=["GET"])
def health():
    if missing_artifacts:
        return jsonify(
            {
                "status": "indisponible",
                "missing": [os.path.basename(path) for path in missing_artifacts],
            }
        ), 503
    return jsonify({"status": "ok", "threshold": threshold})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
