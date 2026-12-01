"""
preprocessing.py
Fase 3 (Preparación de datos) - Predicción de cancelaciones de reservas hoteleras.

Principio rector: TODO lo que "aprende" parámetros a partir de los datos
(percentiles de winsorización, categorías frecuentes, medianas, media/desv. del
escalado, categorías del One-Hot) vive en un Pipeline de scikit-learn que se
ajusta (.fit) SOLO con el conjunto de entrenamiento. Las reglas determinísticas
(sin parámetros aprendidos) se aplican antes de la partición.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
TARGET = "is_canceled"

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11,
    "December": 12,
}

# Variables que se excluyen y por qué (se imprime en el notebook como tabla).
DROP_REASONS = {
    "reservation_status": "Fuga directa: determina is_canceled sin error.",
    "reservation_status_date": "Fuga directa: fecha de cancelación / check-out.",
    "assigned_room_type": "Fuga probable: se asigna en el check-in; las canceladas nunca la reciben.",
    "required_car_parking_spaces": "Fuga probable: se registra durante la estancia (0 cancelaciones con parking > 0).",
    "arrival_date_year": "Deriva temporal: con partición temporal el año de test no existe en train.",
    "arrival_date_week_number": "Redundante con el mes de llegada.",
    "arrival_date_day_of_month": "Ruido: sin relación lógica con la cancelación.",
    "stays_in_weekend_nights": "Reemplazada por total_nights + weekend_share (evita multicolinealidad).",
    "stays_in_week_nights": "Reemplazada por total_nights + weekend_share (corr. 0.87 con total_nights).",
    "adults": "Reemplazada por total_guests (corr. 0.88).",
    "children": "Resumida en total_guests y has_children.",
    "babies": "Resumida en total_guests y has_children.",
    "previous_bookings_not_canceled": "Redundante con is_repeated_guest (corr. 0.76).",
    "company": "94.3 % faltante: se convierte en el indicador has_company.",
    "arrival_date_month": "Reemplazada por codificación cíclica (month_sin, month_cos).",
}


# --------------------------------------------------------------------------- #
# 1. Reglas determinísticas (sin parámetros aprendidos) -> antes de la partición
# --------------------------------------------------------------------------- #
def load_raw(path: str) -> pd.DataFrame:
    """Lee el CSV detectando el separador (el archivo original usa ';', otras
    versiones del dataset usan ','). 'NULL' se interpreta como faltante."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig")


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Elimina copias exactas (todas las columnas). Debe hacerse ANTES de partir,
    para que filas idénticas no queden repartidas entre train y test."""
    n_before = len(df)
    out = df.drop_duplicates(keep="first").reset_index(drop=True)
    return out, n_before - len(out)


def clean_inconsistencies(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Elimina registros lógicamente imposibles. Devuelve (df limpio, bitácora)."""
    steps = [
        ("Reservas con 0 huéspedes",
         lambda d: (d["adults"].fillna(0) + d["children"].fillna(0) + d["babies"]) == 0),
        ("Reservas con 0 noches",
         lambda d: (d["stays_in_weekend_nights"] + d["stays_in_week_nights"]) == 0),
        ("ADR negativo", lambda d: d["adr"] < 0),
    ]
    out, log = df.copy(), []
    for name, fn in steps:
        mask = fn(out)
        log.append({"regla": name, "filas_eliminadas": int(mask.sum())})
        out = out[~mask]
    return out.reset_index(drop=True), pd.DataFrame(log)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ingeniería de características determinística (no aprende de los datos).
    Conserva `arrival_date` solo para ordenar/particionar en el tiempo."""
    d = df.copy()

    # Fecha de llegada (solo para partición temporal; NO es predictora)
    month_num = d["arrival_date_month"].map(MONTHS)
    d["arrival_date"] = pd.to_datetime(
        dict(year=d["arrival_date_year"], month=month_num, day=d["arrival_date_day_of_month"])
    )

    # Faltantes con significado de negocio (constantes, no aprendidas)
    d["children"] = d["children"].fillna(0)
    d["country"] = d["country"].fillna("UNK")
    d["has_agent"] = d["agent"].notna().astype(int)
    d["agent"] = d["agent"].apply(lambda v: "SIN_AGENTE" if pd.isna(v) else str(int(v)))
    d["has_company"] = d["company"].notna().astype(int)
    d["meal"] = d["meal"].replace("Undefined", "SC")  # Undefined == SC según el diccionario

    # Variables derivadas
    d["total_nights"] = d["stays_in_weekend_nights"] + d["stays_in_week_nights"]
    d["weekend_share"] = d["stays_in_weekend_nights"] / d["total_nights"]
    d["total_guests"] = d["adults"] + d["children"] + d["babies"]
    d["has_children"] = ((d["children"] + d["babies"]) > 0).astype(int)
    d["adr_zero"] = (d["adr"] == 0).astype(int)
    d["has_previous_cancellation"] = (d["previous_cancellations"] > 0).astype(int)
    d["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    d["month_cos"] = np.cos(2 * np.pi * month_num / 12)

    return d


def temporal_split(df: pd.DataFrame, test_size: float = 0.20):
    """Partición temporal: entrena con llegadas antiguas, prueba con las más recientes.
    Todas las filas de un mismo día quedan del mismo lado (corte por fecha)."""
    d = df.sort_values("arrival_date", kind="mergesort").reset_index(drop=True)
    cutoff = d["arrival_date"].iloc[int(len(d) * (1 - test_size))]
    train = d[d["arrival_date"] < cutoff].reset_index(drop=True)
    test = d[d["arrival_date"] >= cutoff].reset_index(drop=True)
    return train, test, cutoff


# --------------------------------------------------------------------------- #
# 2. Transformadores que SÍ aprenden de los datos (se ajustan solo con train)
# --------------------------------------------------------------------------- #
class Winsorizer(BaseEstimator, TransformerMixin):
    """Recorta valores extremos al percentil `upper_q` calculado en train."""

    def __init__(self, columns=None, upper_q: float = 0.999):
        self.columns = columns
        self.upper_q = upper_q

    def fit(self, X, y=None):
        self.caps_ = {c: float(X[c].quantile(self.upper_q)) for c in self.columns}
        return self

    def transform(self, X):
        X = X.copy()
        for c, cap in self.caps_.items():
            X[c] = X[c].clip(upper=cap)
        return X


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Agrupa categorías con menos de `min_count` apariciones en train en 'OTRO'."""

    def __init__(self, columns=None, min_count: int = 200):
        self.columns = columns
        self.min_count = min_count

    def fit(self, X, y=None):
        self.keep_ = {}
        for c in self.columns:
            vc = X[c].value_counts()
            self.keep_[c] = set(vc[vc >= self.min_count].index)
        return self

    def transform(self, X):
        X = X.copy()
        for c, keep in self.keep_.items():
            X[c] = X[c].where(X[c].isin(keep), "OTRO")
        return X


# --------------------------------------------------------------------------- #
# 3. Configuración de variables + constructor del pipeline
# --------------------------------------------------------------------------- #
def get_feature_lists(
    include_country: bool = False,
    include_deposit_type: bool = True,
    include_booking_changes: bool = True,
    include_special_requests: bool = True,
) -> dict:
    """Define qué variables entran. Los 'include_*' permiten los análisis de
    sensibilidad que se prometieron en el Parcial 2."""
    skewed = ["lead_time", "adr", "days_in_waiting_list", "total_nights", "previous_cancellations"]
    plain = ["total_guests", "weekend_share"]
    binary = ["is_repeated_guest", "has_company", "has_agent", "has_children",
              "adr_zero", "has_previous_cancellation"]
    cyclic = ["month_sin", "month_cos"]
    cat = ["hotel", "meal", "market_segment", "distribution_channel",
           "reserved_room_type", "customer_type", "agent"]

    if include_booking_changes:
        skewed.append("booking_changes")
    if include_special_requests:
        plain.append("total_of_special_requests")
    if include_deposit_type:
        cat.append("deposit_type")
    if include_country:
        cat.append("country")

    return dict(skewed=skewed, plain=plain, binary=binary, cyclic=cyclic, cat=cat)


def build_preprocessor(feats: dict, min_count: int = 200, winsor_q: float = 0.999) -> Pipeline:
    """Pipeline: winsorización -> agrupación de categorías raras -> imputación,
    log1p, escalado y One-Hot. Se ajusta SOLO con train."""
    numeric_cols = feats["skewed"] + feats["plain"]
    rare_cols = [c for c in ("agent", "country") if c in feats["cat"]]

    skewed_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    columns = ColumnTransformer(
        [
            ("skewed", skewed_pipe, feats["skewed"]),
            ("plain", plain_pipe, feats["plain"]),
            ("bin_cyc", "passthrough", feats["binary"] + feats["cyclic"]),
            ("cat", cat_pipe, feats["cat"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    steps = [("winsor", Winsorizer(columns=numeric_cols, upper_q=winsor_q))]
    if rare_cols:
        steps.append(("rare", RareCategoryGrouper(columns=rare_cols, min_count=min_count)))
    steps.append(("columns", columns))
    return Pipeline(steps)


def all_feature_columns(feats: dict) -> list[str]:
    return feats["skewed"] + feats["plain"] + feats["binary"] + feats["cyclic"] + feats["cat"]
