"""
Fase 5 - Evaluación (test temporal) de los tres modelos de la Fase 4.
Usa el preprocessing.py del repositorio (mismo pipeline de la Fase 3).
Ejecutar desde la raíz del repo clonado.
"""

import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import preprocessing as prep

warnings.filterwarnings("ignore")
SEED = prep.SEED

# ------------------------------------------------------------------ 1. Datos
raw = prep.load_raw("data/hotel_bookings.csv")
df, _ = prep.deduplicate(raw)
df, _ = prep.clean_inconsistencies(df)
df = prep.engineer_features(df)
train_df, test_df, cutoff = prep.temporal_split(df, test_size=0.20)

feats = prep.get_feature_lists(
    include_country=False,
    include_deposit_type=True,
    include_booking_changes=True,
    include_special_requests=True,
)
COLS = prep.all_feature_columns(feats)
X_tr, y_tr = train_df[COLS], train_df[prep.TARGET].astype(int)
X_te, y_te = test_df[COLS], test_df[prep.TARGET].astype(int)
print(
    f"Train {len(X_tr):,} | Test {len(X_te):,} | corte {cutoff.date()} | "
    f"cancelación train {y_tr.mean():.2%} test {y_te.mean():.2%}"
)


# --------------------------------------------- 2. Modelos (hiperparámetros de la Fase 4)
def make(clf):
    return Pipeline(
        [
            ("prep", prep.build_preprocessor(feats, min_count=200, winsor_q=0.999)),
            ("classifier", clf),
        ]
    )


models = {
    "Mayoritario (referencia)": make(DummyClassifier(strategy="most_frequent")),
    "Regresión logística": make(
        LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=1200, random_state=SEED
        )
    ),
    "Random Forest": make(
        RandomForestClassifier(
            n_estimators=40,
            max_depth=16,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        )
    ),
    "SVM lineal": make(
        LinearSVC(C=0.1, class_weight="balanced", max_iter=5000, random_state=SEED)
    ),
}


def score(pipe, X):
    """Puntaje continuo: probabilidad si existe, si no decision_function (SVM)."""
    clf = pipe.named_steps["classifier"]
    if hasattr(clf, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


# ---------------------- 3. Umbral elegido SIN tocar el test (predicciones fuera de pliegue)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
PREC_MIN = 0.70


def pick_threshold(y, s):
    """Umbral de la Fase 1: máximo recall con precisión >= 70 % (en train, fuera de pliegue)."""
    p, r, t = precision_recall_curve(y, s)
    ok = np.where(p[:-1] >= PREC_MIN)[0]
    return t[ok[np.argmax(r[ok])]] if len(ok) else None


# ------------------------------------------------------------------ 4. Ajuste y test
rows, fitted, scores, thr_info = [], {}, {}, {}
for name, pipe in models.items():
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    t_fit = time.time() - t0
    t0 = time.time()
    s = score(pipe, X_te)
    t_pred = time.time() - t0
    fitted[name], scores[name] = pipe, s
    default_pred = pipe.predict(X_te)

    thr, auc_cv = None, np.nan
    if name != "Mayoritario (referencia)":
        method = (
            "predict_proba"
            if hasattr(pipe.named_steps["classifier"], "predict_proba")
            else "decision_function"
        )
        oof = cross_val_predict(
            make(pipe.named_steps["classifier"]), X_tr, y_tr, cv=skf, method=method
        )
        oof = oof[:, 1] if oof.ndim == 2 else oof
        thr = pick_threshold(y_tr, oof)
        auc_cv = roc_auc_score(y_tr, oof)
    thr_info[name] = thr

    base = dict(
        Modelo=name,
        Precision=precision_score(y_te, default_pred, zero_division=0),
        Recall=recall_score(y_te, default_pred),
        F1=f1_score(y_te, default_pred),
        ROC_AUC=roc_auc_score(y_te, s),
        AUC_train=roc_auc_score(y_tr, score(pipe, X_tr)),
        AUC_CV=auc_cv,
        PR_AUC=average_precision_score(y_te, s),
        Brier=brier_score_loss(y_te, s)
        if name in ("Regresión logística", "Random Forest")
        else np.nan,
        t_entrenamiento_s=t_fit,
        t_prediccion_s=t_pred,
    )
    tn, fp, fn, tp = confusion_matrix(y_te, default_pred).ravel()
    base.update(TP=tp, FP=fp, FN=fn, TN=tn, Umbral="por defecto")
    rows.append(base)

    if thr is not None:  # misma métrica con el umbral de la Fase 1
        pred2 = (s >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred2).ravel()
        rows.append(
            dict(
                Modelo=name,
                Precision=precision_score(y_te, pred2, zero_division=0),
                Recall=recall_score(y_te, pred2),
                F1=f1_score(y_te, pred2),
                ROC_AUC=base["ROC_AUC"],
                AUC_train=base["AUC_train"],
                AUC_CV=base["AUC_CV"],
                PR_AUC=base["PR_AUC"],
                Brier=base["Brier"],
                t_entrenamiento_s=t_fit,
                t_prediccion_s=t_pred,
                TP=tp,
                FP=fp,
                FN=fn,
                TN=tn,
                Umbral=f"Fase 1 (prec≥70 % en train, t={thr:.3f})",
            )
        )

res = pd.DataFrame(rows)

# ------------------------------------------------------------ 5. Impacto de negocio
G, C, FN_COST = 189, 40, 378  # supuestos de la Fase 1 (a validar con el hotel)
res["Beneficio_neto"] = res["TP"] * G - res["FP"] * C  # vs. no hacer nada
res["Ingreso_perdido_FN"] = res["FN"] * FN_COST
res["Beneficio_por_1000_reservas"] = res["Beneficio_neto"] / len(y_te) * 1000
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(res.round(3).to_string(index=False))
output_dir = Path(__file__).resolve().parent / "gen"
output_dir.mkdir(exist_ok=True)
res.to_csv(output_dir / "resultados_fase5.csv", index=False)

# ------------------------------------------------------------------------ 6. Gráficas
real = [m for m in models if m != "Mayoritario (referencia)"]
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for m in real:
    fpr, tpr, _ = roc_curve(y_te, scores[m])
    ax[0].plot(fpr, tpr, label=f"{m} (AUC={roc_auc_score(y_te, scores[m]):.3f})")
    p, r, _ = precision_recall_curve(y_te, scores[m])
    ax[1].plot(r, p, label=f"{m} (AP={average_precision_score(y_te, scores[m]):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[0].set(title="Curva ROC (test temporal)", xlabel="FPR", ylabel="TPR")
ax[1].axhline(y_te.mean(), color="k", ls="--", lw=0.8)
ax[1].axhline(PREC_MIN, color="red", ls=":", lw=0.8)
ax[1].set(
    title="Curva Precisión-Recall (test temporal)", xlabel="Recall", ylabel="Precisión"
)
ax[0].legend()
ax[1].legend()
plt.tight_layout()
plt.savefig(output_dir / "curvas_roc_pr.png", dpi=150)
plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, m in zip(ax, real):
    cm = confusion_matrix(y_te, fitted[m].predict(X_te))
    a.imshow(cm, cmap="Blues")
    a.set_title(m)
    a.set_xticks([0, 1])
    a.set_yticks([0, 1])
    a.set_xticklabels(["No cancela", "Cancela"])
    a.set_yticklabels(["No cancela", "Cancela"])
    a.set_xlabel("Predicho")
    a.set_ylabel("Real")
    for i in range(2):
        for j in range(2):
            a.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
plt.tight_layout()
plt.savefig(output_dir / "matrices_confusion.png", dpi=150)
plt.close()

# Importancia de variables (interpretabilidad para 6.3)
names = (
    fitted["Random Forest"]
    .named_steps["prep"]
    .named_steps["columns"]
    .get_feature_names_out()
)
imp = pd.Series(
    fitted["Random Forest"].named_steps["classifier"].feature_importances_, index=names
)
print(
    "\nTop 10 importancias Random Forest:\n",
    imp.sort_values(ascending=False).head(10).round(3),
)
coef = pd.Series(
    fitted["Regresión logística"].named_steps["classifier"].coef_[0], index=names
)
print(
    "\nTop 10 coeficientes |LR|:\n",
    coef.reindex(coef.abs().sort_values(ascending=False).index).head(10).round(3),
)
