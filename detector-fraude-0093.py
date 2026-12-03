import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

print("PEDRO RAMSES MARTINEZ FUENTES NC.0093")
os.makedirs("datos-0093", exist_ok=True)

# Ejercicio No 38: Detección de deshidratación severa en urgencias
datos_deshidratacion = {
    "Paciente_ID": [f"URG-{i:03d}" for i in range(1, 13)],
    "Sodio_Serico_mEq": [138, 140, 154, 158, 139, 137, 141, 138, 155, 160, 152, 156],
    "Turgencia_Piel_Seg": [1, 1, 5, 6, 1, 1, 1, 1, 5, 7, 4, 6],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Hidratado, 1=Deshidratado, -1=Sin etiquetar
}

df = pd.DataFrame(datos_deshidratacion)

df.to_csv("datos-0093/deshidratacion_urgencias.csv", index=False)
print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Hidratado (0)",
    1: "Deshidratado (1)"
}))

# Selección de características y variable objetivo semisupervisada
X = df[["Sodio_Serico_mEq", "Turgencia_Piel_Seg"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 pacientes etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "Hidratado",
    1: "DESHIDRATACIÓN SEVERA"
})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())
print("\nPacientes con deshidratación severa descubiertos automáticamente:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 1)])

# Visualización comparativa
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que sabía urgencias al principio
sns.scatterplot(
    data=df, x="Turgencia_Piel_Seg", y="Sodio_Serico_mEq",
    hue="Etiqueta", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=110, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (Pacientes Sin Etiquetar en Gris) NC.0093")
axes[0].set_xlabel("Turgencia de la Piel (Segundos) NC.0093")
axes[0].set_ylabel("Sodio Sérico (mEq/L) NC.0093")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Turgencia_Piel_Seg", y="Sodio_Serico_mEq",
    hue="Estado_Final", palette={"Hidratado": "dodgerblue", "DESHIDRATACIÓN SEVERA": "crimson"},
    s=110, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Diagnósticos Propagados) NC.0093")
axes[1].set_xlabel("Turgencia de la Piel (Segundos) NC.0093")
axes[1].set_ylabel("Sodio Sérico (mEq/L) NC.0093")

plt.tight_layout()
plt.show()
print("PEDRO RAMSES MARTINEZ FUENTES NC.0093")