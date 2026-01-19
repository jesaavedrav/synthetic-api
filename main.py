import json
import logging
import os
from datetime import datetime
from typing import List, Optional

import boto3
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from botocore.exceptions import NoCredentialsError
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
FEATURE_STORE_DIR = os.path.join(BASE_DIR, "feature_store")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FEATURE_STORE_DIR, exist_ok=True)

S3_BUCKET = os.getenv("MODEL_S3_BUCKET", "unir-patient-data")

dlnet = None
rf = None
rf_label_encoder = None
feature_store_df: Optional[pd.DataFrame] = None
feature_metadata: dict = {}
feature_vector_columns: List[str] = []
feature_store_loaded_at: Optional[str] = None


class PatientData(BaseModel):
    GENERAL_HEALTH: str
    CHECKUP: str
    EXERCISE: str
    SKIN_CANCER: str
    OTHER_CANCER: str
    DEPRESSION: str
    DIABETES: str
    ARTHRITIS: str
    SEX: str
    AGE_CATEGORY: str
    HEIGHT_CM: float
    WEIGHT_KG: float
    BMI: float
    SMOKING_HISTORY: str
    ALCOHOL_CONSUMPTION: float
    FRUIT_CONSUMPTION: float
    GREEN_VEGETABLES_CONSUMPTION: float
    FRIED_POTATO_CONSUMPTION: float


class PredictRequest(BaseModel):
    features: List[float]


class FeatureStorePredictRequest(BaseModel):
    entity_id: str
    model_type: str = "dl"  # dl | rf


GENERAL_HEALTH_MAP = {
    "Poor": 0,
    "Fair": 1,
    "Good": 2,
    "Very Good": 3,
    "Excellent": 4,
}
CHECKUP_MAP = {
    "Within the past year": 0,
    "Within the past 2 years": 1,
    "Within the past 5 years": 2,
    "5 or more years ago": 3,
    "Never": 4,
}
YESNO_MAP = {"No": 0, "Yes": 1}
SEX_MAP = {"Male": 1, "Female": 0}
AGE_CATEGORY_MAP = {
    "18-24": 0,
    "25-29": 1,
    "30-34": 2,
    "35-39": 3,
    "40-44": 4,
    "45-49": 5,
    "50-54": 6,
    "55-59": 7,
    "60-64": 8,
    "65-69": 9,
    "70-74": 10,
    "75-79": 11,
    "80+": 12,
}
SMOKING_HISTORY_MAP = {"No": 0, "Yes": 1}
DIABETES_MAP = {
    "No": 0,
    "Yes": 1,
    "No, pre-diabetes or borderline diabetes": 2,
    "Yes, but only during pregnancy": 3,
}


def get_model_paths(date: str):
    base_path = "exports/models"
    keras_model = f"heart_disease_dl_model_{date}.h5"
    rf_model = f"heart_disease_rf_model_{date}.pkl"
    return (
        f"s3://{S3_BUCKET}/{base_path}/{keras_model}",
        f"s3://{S3_BUCKET}/{base_path}/{rf_model}",
    )


def get_feature_store_paths(date: str):
    features_file = f"heart_disease_features_{date}.csv"
    metadata_file = f"heart_disease_feature_metadata_{date}.json"
    features_path = f"s3://{S3_BUCKET}/exports/features/{features_file}"
    metadata_path = f"s3://{S3_BUCKET}/exports/features/metadata/{metadata_file}"
    return features_path, metadata_path


def download_from_s3(s3_uri: str, local_path: str):
    s3 = boto3.client("s3")
    bucket, key = s3_uri.replace("s3://", "").split("/", 1)
    try:
        logging.info("Descargando %s ...", s3_uri)
        s3.download_file(bucket, key, local_path)
        logging.info("Descarga completada: %s", local_path)
    except NoCredentialsError:
        logging.error(
            "No AWS credentials found. Verifica tus variables de entorno o ~/.aws/credentials."
        )
        raise RuntimeError("No AWS credentials found.")
    except Exception as exc:
        logging.error("Error al descargar %s: %s", s3_uri, exc)
        raise RuntimeError(f"Error al descargar {s3_uri}: {exc}") from exc


def preprocess_patient(data: PatientData):
    return [
        GENERAL_HEALTH_MAP.get(data.GENERAL_HEALTH, 0),
        CHECKUP_MAP.get(data.CHECKUP, 0),
        YESNO_MAP.get(data.EXERCISE, 0),
        YESNO_MAP.get(data.SKIN_CANCER, 0),
        YESNO_MAP.get(data.OTHER_CANCER, 0),
        YESNO_MAP.get(data.DEPRESSION, 0),
        DIABETES_MAP.get(data.DIABETES, 0),
        YESNO_MAP.get(data.ARTHRITIS, 0),
        SEX_MAP.get(data.SEX, 0),
        AGE_CATEGORY_MAP.get(data.AGE_CATEGORY, 0),
        data.HEIGHT_CM,
        data.WEIGHT_KG,
        data.BMI,
        SMOKING_HISTORY_MAP.get(data.SMOKING_HISTORY, 0),
        data.ALCOHOL_CONSUMPTION,
        data.FRUIT_CONSUMPTION,
        data.GREEN_VEGETABLES_CONSUMPTION,
        data.FRIED_POTATO_CONSUMPTION,
    ]


def _get_entity_key() -> str:
    return feature_metadata.get("entity_key", "entity_id")


def _get_label_column() -> str:
    return os.getenv("FEATURE_STORE_LABEL_COLUMN", "label_heart_disease")


def load_models(force_download: bool = False):
    global dlnet, rf, rf_label_encoder
    date = os.getenv("MODEL_DATE", "2025-11-30")
    keras_s3, rf_s3 = get_model_paths(date)
    keras_local = os.path.join(MODELS_DIR, os.path.basename(keras_s3))
    rf_local = os.path.join(MODELS_DIR, os.path.basename(rf_s3))

    if force_download or not os.path.exists(keras_local):
        download_from_s3(keras_s3, keras_local)
    if force_download or not os.path.exists(rf_local):
        download_from_s3(rf_s3, rf_local)

    dlnet = tf.keras.models.load_model(keras_local)
    rf_bundle = joblib.load(rf_local)
    if isinstance(rf_bundle, dict):
        rf = rf_bundle.get("model")
        rf_label_encoder = rf_bundle.get("label_encoder")
        if rf is None:
            raise RuntimeError("El archivo RF no contiene la clave 'model'.")
    else:
        rf = rf_bundle
        rf_label_encoder = None
    logging.info("Modelos cargados correctamente.")


def load_feature_store(force_download: bool = False):
    global feature_store_df, feature_metadata, feature_vector_columns, feature_store_loaded_at

    date = os.getenv("FEATURE_STORE_DATE", os.getenv("MODEL_DATE", "2025-11-30"))
    features_s3, metadata_s3 = get_feature_store_paths(date)

    features_local = os.path.join(FEATURE_STORE_DIR, os.path.basename(features_s3))
    metadata_local = os.path.join(FEATURE_STORE_DIR, os.path.basename(metadata_s3))

    if force_download or not os.path.exists(features_local):
        download_from_s3(features_s3, features_local)
    if force_download or not os.path.exists(metadata_local):
        download_from_s3(metadata_s3, metadata_local)

    feature_store_df = pd.read_csv(features_local)
    with open(metadata_local, "r", encoding="utf-8") as meta_file:
        feature_metadata = json.load(meta_file)

    entity_key = _get_entity_key()
    if entity_key not in feature_store_df.columns:
        raise RuntimeError(f"Columna {entity_key} no existe en el feature store.")
    feature_store_df[entity_key] = feature_store_df[entity_key].astype(str)

    label_column = _get_label_column()
    excluded = {entity_key, label_column, "feature_ts"}
    feature_vector_columns = [
        feat["name"]
        for feat in feature_metadata.get("features", [])
        if feat["name"] not in excluded
    ]
    if not feature_vector_columns:
        feature_vector_columns = [
            col for col in feature_store_df.columns if col not in excluded
        ]

    missing_columns = [
        col for col in feature_vector_columns if col not in feature_store_df.columns
    ]
    if missing_columns:
        raise RuntimeError(f"Columnas faltantes en feature store: {missing_columns}")

    feature_store_loaded_at = datetime.utcnow().isoformat()
    logging.info(
        "Feature store cargado (%s filas, %s columnas).",
        len(feature_store_df),
        len(feature_vector_columns),
    )


def _ensure_feature_store_ready():
    if feature_store_df is None or not feature_vector_columns:
        raise HTTPException(
            status_code=503, detail="Feature store no se ha cargado todavía."
        )


def _get_feature_row(entity_id: str):
    _ensure_feature_store_ready()
    entity_key = _get_entity_key()
    matches = feature_store_df[feature_store_df[entity_key] == str(entity_id)]
    if matches.empty:
        raise HTTPException(
            status_code=404, detail=f"No se encontró entity_id={entity_id}"
        )
    return matches.iloc[0]


def _build_feature_vector(row):
    values = []
    for column in feature_vector_columns:
        value = row[column]
        if pd.isna(value):
            raise HTTPException(
                status_code=400,
                detail=f"El feature {column} contiene NaN para entity_id={row[_get_entity_key()]}",
            )
        values.append(float(value))
    return values


def _normalize_prediction(pred) -> List:
    arr = np.asarray(pred)
    return arr.reshape(-1).tolist()


def _predict_with_model(features: List[float], model_type: str):
    model = model_type.lower()
    arr = np.array([features], dtype=float)

    if model == "dl":
        if dlnet is None:
            raise HTTPException(status_code=500, detail="DL model not loaded")
        prediction = dlnet.predict(arr)
        prediction = _normalize_prediction(prediction)
    elif model == "rf":
        if rf is None:
            raise HTTPException(status_code=500, detail="RF model not loaded")
        raw_pred = rf.predict(arr)
        numeric_pred = raw_pred
        if not np.issubdtype(numeric_pred.dtype, np.number):
            if rf_label_encoder is not None:
                numeric_pred = rf_label_encoder.transform(raw_pred)
            else:
                mapping = {"yes": 1.0, "no": 0.0}
                numeric_pred = np.vectorize(
                    lambda x: mapping.get(str(x).lower(), float("nan"))
                )(raw_pred)
        prediction = _normalize_prediction(numeric_pred.astype(float))
    else:
        raise HTTPException(
            status_code=400, detail="model_type debe ser 'dl' o 'rf'"
        )

    return prediction, model


@app.post("/predict/patient")
def predict_patient(data: PatientData):
    features = preprocess_patient(data)
    prediction, _ = _predict_with_model(features, "dl")
    return {"prediction": prediction, "features": features}


@app.post("/predict/patient/rf")
def predict_patient_rf(data: PatientData):
    features = preprocess_patient(data)
    prediction, _ = _predict_with_model(features, "rf")
    return {"prediction": prediction, "features": features}


@app.post("/predict/dl")
def predict_dl(req: PredictRequest):
    prediction, _ = _predict_with_model(req.features, "dl")
    return {"prediction": prediction}


@app.post("/predict/rf")
def predict_rf(req: PredictRequest):
    prediction, _ = _predict_with_model(req.features, "rf")
    return {"prediction": prediction}


@app.post("/predict/feature-store")
def predict_from_feature_store(req: FeatureStorePredictRequest):
    row = _get_feature_row(req.entity_id)
    vector = _build_feature_vector(row)
    prediction, model = _predict_with_model(vector, req.model_type)
    return {
        "entity_id": req.entity_id,
        "model": model,
        "feature_ts": row.get("feature_ts"),
        "prediction": prediction,
        "features": vector,
        "feature_columns": feature_vector_columns,
    }


@app.get("/feature-store/status")
def feature_store_status():
    _ensure_feature_store_ready()
    return {
        "rows": int(feature_store_df.shape[0]),
        "columns": feature_vector_columns,
        "loaded_at": feature_store_loaded_at,
        "entity_key": _get_entity_key(),
        "metadata_version": feature_metadata.get("feature_store_version"),
    }


@app.post("/feature-store/refresh")
def refresh_feature_store():
    try:
        load_feature_store(force_download=True)
        return {
            "status": "ok",
            "rows": int(feature_store_df.shape[0]),
            "loaded_at": feature_store_loaded_at,
        }
    except Exception as exc:
        logging.error("No se pudo refrescar el feature store: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.on_event("startup")
def on_startup():
    logging.basicConfig(level=logging.INFO)
    load_models()
    load_feature_store()

