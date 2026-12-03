"""Limpieza, entrenamiento y evaluación: Regresión Lineal Múltiple vs Árbol de Decisión."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

df = pd.read_csv("dataset_bovino.csv")
n0 = len(df)
# 1. Limpieza: faltantes -> mediana; atípicos del objetivo -> regla IQR
df["Altura_Cruz_Nac_Cm"] = df["Altura_Cruz_Nac_Cm"].fillna(df["Altura_Cruz_Nac_Cm"].median())
q1, q3 = df["Peso_Final_Kg"].quantile([.25, .75])
iqr = q3 - q1
df = df[df["Peso_Final_Kg"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]
print(f"Registros: {n0} -> {len(df)} tras eliminar atípicos")

cat = ["Raza_Padre", "Raza_Madre"]
num = [c for c in df.columns if c not in cat + ["Peso_Final_Kg"]]
X, y = df[cat + num], df["Peso_Final_Kg"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ("num", StandardScaler(), num),
])

lineal = Pipeline([("pre", pre), ("modelo", LinearRegression())])
arbol = GridSearchCV(
    Pipeline([("pre", pre), ("modelo", DecisionTreeRegressor(random_state=42))]),
    {"modelo__max_depth": [3, 4, 5, 6, 8, 10, None],
     "modelo__min_samples_leaf": [1, 5, 10, 20]},
    cv=5, scoring="neg_root_mean_squared_error")

res = {}
for nombre, m in [("Regresión Lineal", lineal), ("Árbol de Decisión", arbol)]:
    m.fit(X_tr, y_tr)
    est = m.best_estimator_ if hasattr(m, "best_estimator_") else m
    p = est.predict(X_te)
    cv = -cross_val_score(est, X_tr, y_tr, cv=5, scoring="neg_root_mean_squared_error")
    res[nombre] = {
        "MSE": mean_squared_error(y_te, p), "RMSE": mean_squared_error(y_te, p) ** .5,
        "MAE": mean_absolute_error(y_te, p), "R2": r2_score(y_te, p),
        "RMSE_CV": cv.mean(), "pred": p, "est": est}
    if hasattr(m, "best_params_"):
        res[nombre]["params"] = m.best_params_

tabla = pd.DataFrame({k: {m: v[m] for m in ["MSE", "RMSE", "MAE", "R2", "RMSE_CV"]}
                      for k, v in res.items()}).T.round(3)
print(tabla)
print("Mejores hiperparámetros árbol:", res["Árbol de Decisión"]["params"])
tabla.to_csv("metricas.csv")

mejor = min(res, key=lambda k: res[k]["RMSE"])
print("Modelo seleccionado:", mejor)
joblib.dump({"modelo": res[mejor]["est"], "nombre": mejor,
             "rmse": res[mejor]["RMSE"], "r2": res[mejor]["R2"]}, "modelo_bovino.joblib")

# Coeficientes del modelo lineal
lin = res["Regresión Lineal"]["est"]
nombres = lin.named_steps["pre"].get_feature_names_out()
coef = pd.Series(lin.named_steps["modelo"].coef_, index=nombres).sort_values()
coef.round(2).to_csv("coeficientes_lineal.csv")

# Figuras
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, (k, v) in zip(axs, res.items()):
    ax.scatter(y_te, v["pred"], s=14, alpha=.6)
    lo, hi = y_te.min(), y_te.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title(f"{k}\nRMSE = {v['RMSE']:.1f} kg · R² = {v['R2']:.3f}")
    ax.set_xlabel("Peso real (kg)")
axs[0].set_ylabel("Peso predicho (kg)")
fig.suptitle("Figura 1. Peso real vs. predicho (conjunto de prueba)")
fig.tight_layout(); fig.savefig("fig1_real_vs_predicho.png", dpi=150)

arb = res["Árbol de Decisión"]["est"]
imp = pd.Series(arb.named_steps["modelo"].feature_importances_,
                index=arb.named_steps["pre"].get_feature_names_out())
imp.index = [i.split("__")[1] for i in imp.index]
imp = imp.sort_values().tail(10)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(imp.index, imp.values)
ax.set_title("Figura 2. Importancia de variables (Árbol de Decisión)")
ax.set_xlabel("Importancia relativa")
fig.tight_layout(); fig.savefig("fig2_importancia.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(y, bins=30)
ax.set_title("Figura 3. Distribución del peso final (kg)")
ax.set_xlabel("Peso final a 18 meses (kg)"); ax.set_ylabel("Frecuencia")
fig.tight_layout(); fig.savefig("fig3_distribucion.png", dpi=150)

json.dump({k: {m: float(v[m]) for m in ["MSE", "RMSE", "MAE", "R2", "RMSE_CV"]}
           for k, v in res.items()} | {"seleccionado": mejor,
           "params_arbol": res["Árbol de Decisión"]["params"],
           "n_limpio": len(df), "n_train": len(X_tr), "n_test": len(X_te)},
          open("resultados.json", "w"), indent=2, ensure_ascii=False, default=str)
