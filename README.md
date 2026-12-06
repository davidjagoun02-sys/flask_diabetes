# Application de prédiction du risque de diabète

Application Flask en français utilisant un modèle XGBoost, un scaler et un seuil de décision enregistrés.

> **Important :** cette application fournit une estimation issue d’un modèle et ne pose pas de diagnostic. Elle ne remplace pas l’avis d’un professionnel de santé.
>
> La réponse est **Oui** si le modèle estime un risque élevé au seuil défini, et **Non** dans le cas contraire. Cela ne confirme ni n’exclut un diagnostic de diabète.

## Structure

```text
flask_diabetes/
├── app.py
├── models/
│   ├── diabetes_model_xgb.pkl
│   ├── scaler.pkl
│   └── seuil_xgb.pkl
├── static/
│   └── style.css
├── templates/
│   └── index.html
├── requirements.txt
└── requirements-dev.txt
```

Les trois fichiers `.pkl` doivent se trouver dans `models/`. Le projet Drive contient déjà ces artefacts.

## Installation et lancement

Utilisez Python 3.12. Les versions de `scikit-learn` et `xgboost` nécessaires au modèle sont indiquées dans `requirements.txt`.

```bash
python -m venv .venv
```

Activez ensuite l’environnement virtuel :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installez les dépendances et démarrez l’application :

```bash
python -m pip install -r requirements.txt
python app.py
```

Ouvrez ensuite <http://127.0.0.1:5000/>. Les fichiers HTML utilisent le moteur de modèles Flask : ouvrir `templates/index.html` directement ne permet pas de rendre les variables Jinja.

## Routes

- `GET /` : formulaire web.
- `POST /predict_form` : prédiction depuis le formulaire.
- `POST /predict` : API JSON.
- `GET /health` : état de disponibilité et seuil chargé.

Exemple de requête API :

```json
{
  "Pregnancies": 2,
  "Glucose": 150,
  "BloodPressure": 80,
  "SkinThickness": 30,
  "Insulin": 120,
  "BMI": 32.0,
  "DiabetesPedigreeFunction": 0.5,
  "Age": 45
}
```

Envoyez cet objet en `POST` sur `/predict` avec `Content-Type: application/json`. Les huit champs sont obligatoires; les valeurs doivent être finies et supérieures ou égales à zéro. `Pregnancies` et `Age` doivent être des nombres entiers, et l’âge doit être d’au moins un an.

## Tests

Installez les dépendances de développement puis lancez :

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```
