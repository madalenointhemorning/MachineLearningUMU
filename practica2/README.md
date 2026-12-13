# Predicción de la demanda eléctrica diaria

> **Máster Universitario en Inteligencia Artificial — Universidad de Murcia**  
> **Asignatura:** Machine Learning | **Curso:** 2026/2027

## Descripción

Esta práctica aborda la predicción de la demanda eléctrica diaria del sistema peninsular español para los siete días siguientes. Se utilizan datos públicos de Red Eléctrica de España (REE) entre el 1 de enero de 2021 y el 31 de diciembre de 2023. El modelo final es LightGBM con estrategia recursiva.

## Integrantes

| Nombre | Usuario de GitHub |
| :--- | :--- |
| Álvaro Arcís Reverte | `@devuelvanlapeseta` |
| Alejandro Nicolás Navarro | `@madalenointhemorning` |

## Estructura

```text
practica2/
├── data/
│   ├── raw/                         # Datos originales de REE
│   └── processed/                   # Train, test y series preparadas
├── docs/
│   ├── memoria/                     # Memoria técnica (PDF, LaTeX y referencias)
│   └── decisiones.md                # Registro de decisiones y avances
├── enunciado/                       # Enunciado de la práctica
├── figuras/                         # Gráficas del EDA y del modelado
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocesamiento.ipynb
│   └── 03_modelado.ipynb
├── requirements.txt
├── Uso_IA.pdf                       # Informe de uso de IA
└── README.md
```

## Reproducción

Se recomienda Python 3.11. Desde esta carpeta, crea un entorno e instala las dependencias (incluye la librería holidays, que no es parte las librerías dadas por la asignatura):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Ejecuta los notebooks en orden:

1. `01_eda.ipynb`: análisis exploratorio de los datos y de la demanda diaria.
2. `02_preprocesamiento.ipynb`: tratamiento de datos ausentes, partición cronológica y guardado de los conjuntos preparados.
3. `03_modelado.ipynb`: comparación y ajuste de Ridge, Random Forest y LightGBM; evaluación final en test.

La partición temporal reserva los datos del 1 de julio al 31 de diciembre de 2023 para test. El preprocesamiento genera los archivos que utiliza el notebook de modelado en `data/processed/`.

## Entregables

- **Memoria técnica:** `docs/memoria/memoria.pdf` (fuente: `docs/memoria/memoria.tex`).
- **Informe de uso de IA:** `Uso_IA.pdf` (fuente: `Uso_IA.tex`).
- **Análisis y código:** notebooks de `notebooks/` y figuras de `figuras/`.
