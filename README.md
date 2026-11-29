# Proyecto Final – Cancelaciones de reservas hoteleras (CRISP-DM)

# Estudiantes: Edwin Santos, Luifred Zárate, Antonio Ng, Ángel Samudio, Ana Guerra

## Estructura
```
data/hotel_bookings.csv      <- colocar aquí el dataset original
data/processed/              <- se genera al ejecutar el notebook
preprocessing.py             <- funciones y pipeline de la Fase 3
fase3_preparacion_datos.ipynb
requirements.txt
```

## Cómo ejecutar
```
pip install -r requirements.txt
jupyter notebook fase3_preparacion_datos.ipynb   # Run All
```
Semilla aleatoria fija (`SEED = 42`). El notebook guarda en `data/processed/` el pipeline
ajustado y las matrices train/test que usará la Fase 4 (Modelado).
