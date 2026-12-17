from functools import lru_cache

import joblib
from fastapi import FastAPI
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

# Initialisation de FastAPI
app = FastAPI(title="Iris MLOps API")

# Instrumentation Prometheus
Instrumentator().instrument(app).expose(app)

# Compteur des prédictions par classe
PREDICTIONS = Counter(
    "iris_predictions_total",
    "Number of Iris predictions",
    ["classe"],
)


# Structure des données reçues
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Chargement du modèle avec cache
@lru_cache
def get_model():
    return joblib.load("model.joblib")


# Accueil
@app.get("/")
def home():
    return {"message": "Iris API"}


# Vérification de disponibilité
@app.get("/health")
def health():
    get_model()
    return {"status": "UP"}


# Prédiction
@app.post("/predict")
def predict(data: IrisInput):

    model = get_model()

    features = [
        [
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width,
        ]
    ]

    prediction = int(model.predict(features)[0])

    PREDICTIONS.labels(classe=str(prediction)).inc()

    return {"prediction": prediction}
