"""Genera un dataset sintético calibrado con parámetros zootécnicos de referencia
para ganado de carne en Comayagua, Honduras. Edad objetivo: 18 meses (540 días).
IMPORTANTE: los datos son simulados; deben declararse así en el informe."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

razas_padre = ["Brahman", "Charolais", "Angus", "Nelore", "Simmental", "Gyr", "Girolando"]
p_padre = [0.28, 0.12, 0.12, 0.16, 0.12, 0.10, 0.10]
razas_madre = ["Brahman", "Pardo Suizo", "Criollo", "Mestizo", "Gyr", "Girolando"]
p_madre = [0.22, 0.18, 0.12, 0.22, 0.10, 0.16]

# Efecto racial aproximado sobre el peso a 18 meses (kg, relativo a Brahman)
ef_padre = {"Brahman": 0, "Charolais": 28, "Angus": 15, "Nelore": 5, "Simmental": 22,
            "Gyr": -12, "Girolando": -8}  # razas lecheras: menor aptitud cárnica
ef_madre = {"Brahman": 0, "Pardo Suizo": 12, "Criollo": -18, "Mestizo": -6, "Gyr": -10, "Girolando": 4}  # Girolando: buena habilidad materna (leche)
# Razas europeas responden mejor a la suplementación (interacción)
europea = {"Charolais", "Angus", "Simmental"}

rp = rng.choice(razas_padre, N, p=p_padre)
rm = rng.choice(razas_madre, N, p=p_madre)
peso_padre = rng.normal(800, 70, N).clip(650, 950)
peso_madre = rng.normal(490, 45, N).clip(400, 600)
partos = rng.choice([1, 2, 3, 4, 5, 6, 7], N, p=[.2, .2, .18, .15, .12, .1, .05])
sexo = rng.integers(0, 2, N)
peso_nac = (27 + 0.012 * (peso_madre - 400) + 0.008 * (peso_padre - 650)
            + 2.2 * sexo + rng.normal(0, 2.3, N)).clip(26, 42)
altura_nac = (64 + 0.45 * (peso_nac - 26) + rng.normal(0, 2.5, N)).clip(65, 82)
tipo_parto = (rng.random(N) < np.where(peso_nac > 38, 0.25, 0.07)).astype(int)
alimentacion = rng.choice([1, 2, 3], N, p=[0.4, 0.4, 0.2])
sanitario = (rng.random(N) < 0.65).astype(int)
gdp = (0.45 + 0.12 * (alimentacion - 1) + 0.05 * sexo
       + rng.normal(0, 0.07, N)).clip(0.25, 1.0)

ef_partos = np.select([partos == 1, partos <= 6], [-14, 0], -8)
interaccion = np.where(np.isin(rp, list(europea)) & (alimentacion == 3), 25, 0)

peso_final = (
    95
    + 2.6 * peso_nac
    + 0.12 * (peso_padre - 650)
    + 0.10 * (peso_madre - 400)
    + np.vectorize(ef_padre.get)(rp) + np.vectorize(ef_madre.get)(rm)
    + 22 * sexo + 0.8 * (altura_nac - 65)
    - 10 * tipo_parto
    + 18 * (alimentacion - 1)
    + 150 * (gdp - 0.45)
    + interaccion + ef_partos
)
# Mal control sanitario reduce entre 8 % y 20 % el peso final
peso_final = peso_final * np.where(sanitario == 1, 1, 1 - rng.uniform(0.08, 0.20, N))
peso_final = peso_final + rng.normal(0, 14, N)

df = pd.DataFrame({
    "Raza_Padre": rp, "Raza_Madre": rm,
    "Peso_Padre_Kg": peso_padre.round(1), "Peso_Madre_Kg": peso_madre.round(1),
    "Edad_Madre_Partos": partos, "Sexo_Cria": sexo,
    "Peso_Nacimiento_Kg": peso_nac.round(1), "Altura_Cruz_Nac_Cm": altura_nac.round(1),
    "Tipo_Parto": tipo_parto, "Sistema_Alimentacion": alimentacion,
    "Ganancia_Diaria_Est": gdp.round(3), "Control_Sanitario": sanitario,
    "Peso_Final_Kg": peso_final.round(1),
})
# Algunos faltantes y atípicos para practicar la limpieza
idx = rng.choice(N, 12, replace=False)
df.loc[idx[:8], "Altura_Cruz_Nac_Cm"] = np.nan
df.loc[idx[8:], "Peso_Final_Kg"] = df.loc[idx[8:], "Peso_Final_Kg"] * 2.5
df.to_csv("dataset_bovino.csv", index=False)
print(df.describe().round(1).T)
