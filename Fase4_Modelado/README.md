# Fase 4: Modelado (Modeling)

## Descripción

En esta fase del proyecto CRISP-DM se desarrollaron y compararon tres algoritmos de aprendizaje automático para predecir la cancelación de reservas hoteleras (`is_canceled`).

### 1. Algoritmos utilizados

- **Regresión Logística:** modelo base (*baseline*) para establecer una referencia de rendimiento.
- **Random Forest:** algoritmo de ensamble basado en árboles de decisión.
- **SVM Lineal:** modelo de clasificación basado en máquinas de vectores de soporte.

### 2. Diseño experimental

Se implementó validación cruzada estratificada de cinco particiones (*Stratified K-Fold*) y ajuste de hiperparámetros mediante `GridSearchCV`, utilizando principalmente el F1-score para comparar los modelos.

### 3. Estructura de archivos

| Archivo o carpeta | Descripción |
|---|---|
| `Fase4_Modelado_HotelBookings.ipynb` | Notebook con la implementación y experimentación de los algoritmos. |
| `preprocessing.py` | Funciones de preparación y procesamiento de datos. |
| `Informe_Fase4_Modelado_Ajustado.docx` | Informe académico de la fase. |
| `resultados/` | Archivos CSV con resultados de validación y análisis de sensibilidad. |
| `modelos/` | Modelos entrenados en formato JOBLIB y metadatos del experimento. |

### 4. Resultados

| Algoritmo | F1-score promedio |
|---|---:|
| Random Forest | 0.6153 |
| Regresión Logística | 0.5823 |
| SVM Lineal | 0.5813 |

Random Forest obtuvo el mejor rendimiento promedio, por lo que se considera el principal candidato para la siguiente fase.

### 5. Ejecución

Para ejecutar el notebook se requiere Python 3, Jupyter Notebook y las dependencias utilizadas en el proyecto. El archivo `hotel_bookings.csv` debe estar disponible en la ubicación esperada por el código.

**Siguiente etapa:** Fase 5 – Evaluación (Evaluation), donde se analizará el rendimiento de los modelos utilizando el conjunto de prueba reservado.
