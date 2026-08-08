import mlflow
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Breast Cancer Classification API",
    description="MLOps prediction API using MLflow Model Registry",
    version="1.0.0"
)


# --------------------------------------------------
# Load registered model
# --------------------------------------------------

MODEL_NAME = "BreastCancerClassifier"
MODEL_VERSION = "1"

MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

model = mlflow.pyfunc.load_model(MODEL_URI)


# --------------------------------------------------
# Input schema
# --------------------------------------------------

class PredictionInput(BaseModel):

    mean_radius: float
    mean_texture: float
    mean_perimeter: float
    mean_area: float
    mean_smoothness: float
    mean_compactness: float
    mean_concavity: float
    mean_concave_points: float
    mean_symmetry: float
    mean_fractal_dimension: float

    radius_error: float
    texture_error: float
    perimeter_error: float
    area_error: float
    smoothness_error: float
    compactness_error: float
    concavity_error: float
    concave_points_error: float
    symmetry_error: float
    fractal_dimension_error: float

    worst_radius: float
    worst_texture: float
    worst_perimeter: float
    worst_area: float
    worst_smoothness: float
    worst_compactness: float
    worst_concavity: float
    worst_concave_points: float
    worst_symmetry: float
    worst_fractal_dimension: float


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Breast Cancer Classification API is running"
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(data: PredictionInput):

    input_data = pd.DataFrame(
        [[
            data.mean_radius,
            data.mean_texture,
            data.mean_perimeter,
            data.mean_area,
            data.mean_smoothness,
            data.mean_compactness,
            data.mean_concavity,
            data.mean_concave_points,
            data.mean_symmetry,
            data.mean_fractal_dimension,

            data.radius_error,
            data.texture_error,
            data.perimeter_error,
            data.area_error,
            data.smoothness_error,
            data.compactness_error,
            data.concavity_error,
            data.concave_points_error,
            data.symmetry_error,
            data.fractal_dimension_error,

            data.worst_radius,
            data.worst_texture,
            data.worst_perimeter,
            data.worst_area,
            data.worst_smoothness,
            data.worst_compactness,
            data.worst_concavity,
            data.worst_concave_points,
            data.worst_symmetry,
            data.worst_fractal_dimension
        ]],
        columns=[
            "mean radius",
            "mean texture",
            "mean perimeter",
            "mean area",
            "mean smoothness",
            "mean compactness",
            "mean concavity",
            "mean concave points",
            "mean symmetry",
            "mean fractal dimension",

            "radius error",
            "texture error",
            "perimeter error",
            "area error",
            "smoothness error",
            "compactness error",
            "concavity error",
            "concave points error",
            "symmetry error",
            "fractal dimension error",

            "worst radius",
            "worst texture",
            "worst perimeter",
            "worst area",
            "worst smoothness",
            "worst compactness",
            "worst concavity",
            "worst concave points",
            "worst symmetry",
            "worst fractal dimension"
        ]
    )

    prediction = model.predict(input_data)

    return {
        "prediction": int(prediction[0])
    }
