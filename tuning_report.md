# StreamLoop — Informe de ajuste del modelo de churn

Notebook: `tune_churn.ipynb` · Modelo: `RandomForestClassifier` dentro de un `Pipeline` (imputación de mediana + escalado para las numéricas, one-hot para las categóricas).
Datos: Telco Customer Churn (7.043 clientes, 26,5 % churn). Split estratificado 80/20 (`random_state=42`). Validación cruzada: `StratifiedKFold(5, shuffle=True)`.

## 1. Métrica elegida: F2-score

A StreamLoop le cuesta mucho más un cliente que cancela sin que lo detectemos (falso negativo) que una oferta de retención innecesaria (falso positivo).

- **Accuracy** (la métrica por defecto) no sirve: predecir siempre "No churn" ya da ~73,5 %.
- **Recall puro** tampoco: se maximiza marcando a todos como churn.
- **F2** pondera el recall 4 veces más que la precisión (β² = 4). Premia detectar churners sin dejar de penalizar los falsos positivos masivos.

Se usó como `scoring` en las dos búsquedas. Recall, precisión, F1, ROC-AUC y accuracy se reportan como contexto, siempre las mismas para el baseline y para el modelo final.

## 2. Proceso

1. **Baseline**: pipeline con hiperparámetros por defecto, entrenado en train y evaluado en test (primer uso del test).
2. **`RandomizedSearchCV`** (40 combinaciones × 5 folds, `n_jobs=-1`, solo sobre `X_train`) en un espacio amplio: `n_estimators` 100–600, `max_depth` None/4–20, `min_samples_split` 2–40, `min_samples_leaf` 1–30, `max_features` sqrt/log2/0.3/0.5, `class_weight` None/balanced/balanced_subsample, `criterion` gini/entropy.
   Mejor F2 en CV: **0.7244**. Hallazgos: todo el top 12 usa pesos de clase balanceados; los mejores tienen `max_depth` 6–10 y hojas de tamaño medio-alto.
3. **`GridSearchCV`** acotado a esa región (36 combinaciones × 5 folds): `class_weight="balanced"`, `n_estimators=300`, `min_samples_split=10`, `max_depth` [6, 8, 10], `min_samples_leaf` [5, 10, 20], `max_features` [sqrt, log2], `criterion` [gini, entropy].
   Mejor F2 en CV: **0.7275**. `refit=True` (por defecto) reentrenó el mejor modelo con todo `X_train`; no hubo reentrenamiento manual.
4. **Evaluación final** en test, una única vez (segundo y último uso del test).

## 3. Estabilidad y elección del modelo final

| Candidato | max_depth | min_samples_leaf | max_features | F2 medio (CV) | std entre folds | peor fold |
|---|---|---|---|---|---|---|
| **#1 (elegido)** | 8 | 20 | log2 | **0.7275** | 0.0221 | 0.6965 |
| #2 (más estable) | 8 | 10 | sqrt | 0.7260 | **0.0135** | 0.7039 |

- Con la regla de 1 error estándar (SE = 0.0099), **30 de 36** combinaciones quedan estadísticamente empatadas con la mejor. Dentro de esta región las diferencias son menores que el ruido entre folds; la mejora real vino de lo que encontró la búsqueda aleatoria (pesos balanceados + árboles poco profundos).
- El #2 es más estable (std un 39 % menor), pero solo gana 0.007 puntos de F2 en el peor fold y su media es más baja.
- **Decisión:** me quedo con el #1, la mejor media, que ya entregó `refit=True`. La diferencia de estabilidad no es material para el negocio. Si StreamLoop priorizara un rendimiento muy predecible mes a mes, el #2 sería igual de defendible.

**Hiperparámetros finales:** `class_weight="balanced"`, `criterion="gini"`, `max_depth=8`, `max_features="log2"`, `min_samples_leaf=20`, `min_samples_split=10`, `n_estimators=300`, `random_state=42`.

## 4. Baseline vs. modelo ajustado (test set, 1.409 clientes, 374 churners)

| Métrica | Baseline (default) | Ajustado | Diferencia |
|---|---|---|---|
| **F2** | 0.5042 | **0.7236** | +0.2194 |
| Recall | 0.4813 | 0.8021 | +0.3209 |
| Precisión | 0.6228 | 0.5199 | −0.1029 |
| F1 | 0.5430 | 0.6309 | +0.0879 |
| ROC-AUC | 0.8200 | 0.8429 | +0.0228 |
| Accuracy | 0.7850 | 0.7509 | −0.0341 |

| | Baseline | Ajustado |
|---|---|---|
| Churners no detectados (FN) | 194 | **74** |
| Ofertas innecesarias (FP) | 109 | 277 |

El modelo ajustado detecta 120 churners más, a cambio de 168 ofertas de retención innecesarias más. Como un churner perdido cuesta bastante más que una oferta, el intercambio va en la dirección que pide el negocio. Bajan la accuracy y la precisión, como era de esperar al optimizar para el recall. El F2 en test (0.7236) coincide con el de CV (0.7275), así que no hay señales de sobreajuste a la búsqueda.

## 5. Siguientes pasos posibles

- Ajustar el **umbral de decisión** (ahora es 0.5) con validación cruzada sobre train, según el coste real de cada error.
- Comparar con otro clasificador (p. ej. regresión logística o gradient boosting) usando el mismo protocolo.
