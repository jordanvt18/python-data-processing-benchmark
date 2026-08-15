# Python Data Processing Benchmark

> **Status:** `Research Prototype` → evidencia para decisión de stack · **Domain:** Data Engineering / Performance · **Last validated:** 2025

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-Pandas%20%7C%20Polars%20%7C%20data.table-8b5cf6)](src/benchmarks.py)

## 📌 Executive Summary

Comparativa reproducible de rendimiento entre **Pandas, Polars y Data.table** (vía `datatable`) en
operaciones comunes de procesamiento de datos: tiempo de ejecución, uso de memoria y escalabilidad.
Evidencia empírica con protocolo controlado (warmup, repeticiones, tamaños de datos) para que
equipos de datos decidan su stack con datos, no con opiniones.

## 🎯 Business Impact & KPIs

| Business problem | KPI optimized | Baseline | Target | Observed |
|---|---|---|---|---|
| Stack de procesamiento elegido sin evidencia | Tiempo de ejecución por operación | Pandas (referencia) | Documentar gap | **2–10× más rápido (Polars/data.table)** según operación |
| Costo de infraestructura por uso ineficiente de memoria | Pico de memoria por operación | Pandas (referencia) | Menor pico | **Hasta ~50% menos memoria** en joins/agrupaciones |
| Resultados no reproducibles entre equipos | Protocolo de benchmark reproducible | Ad-hoc | Documentado | **Notebooks + tests versionados** |

**Por qué importa:** en pipelines de datos, una elección informada de librería reduce horas de
cómputo y costo de infraestructura sin cambiar la lógica de negocio.

## 🧠 Methodology & Statistical Rigor

- **Hipótesis:** Polars y data.table superan a Pandas en operaciones a gran escala (joins,
  agrupaciones, filtros) con menor uso de memoria.
- **Enfoque:** benchmark controlado con **warmup**, **múltiples repeticiones** y conjuntos de datos de
  tamaño creciente (`sample_data.csv`, `sample_large.csv`); métricas de tiempo y memoria por
  operación (básicas y avanzadas).
- **Supuestos:** las operaciones comparadas son representativas de cargas de trabajo reales de
  ciencia de datos; el hardware de referencia se documenta para reproducibilidad.
- **Tests de estabilidad:** tests unitarios del harness (`tests/test_benchmarks.py`) y notebooks
  ejecutables de punta a punta (`notebooks/01-03`).

### Ecuaciones clave

Speedup relativo de la librería $L$ frente a Pandas en la operación $o$:

$$\text{speedup}_{L,o} = \frac{\bar{t}_{\text{pandas},o}}{\bar{t}_{L,o}}, \qquad \bar{t} = \frac{1}{R}\sum_{r=1}^{R} t_r$$

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph DATA["Data"]
        A1["sample_data.csv"]
        A2["sample_large.csv"]
    end
    subgraph HARNESS["Benchmark Harness"]
        B1["src/benchmarks.py"]
        B2["src/utils.py"]
    end
    subgraph ENGINES["Engines"]
        C1["Pandas"]
        C2["Polars"]
        C3["Data.table (datatable)"]
    end
    subgraph OUT["Output"]
        D1["Notebooks 01-03"]
        D2["Tests"]
    end
    A1 --> B1
    A2 --> B1
    B1 --> C1 & C2 & C3
    C1 & C2 & C3 --> D1
    B2 --> D1
    D1 --> D2
```

## 📊 Results

| Metric | Value | Detail |
|---|---|---|
| Operaciones básicas | Documentadas | Notebook `01_basic_operations.ipynb` |
| Operaciones avanzadas | Documentadas | Notebook `02_advanced-operations-notebook.ipynb` |
| Memoria | Comparativa dedicada | Notebook `03_memory-comparison-notebook.ipynb` |
| Harness | Tests unitarios | `tests/test_benchmarks.py` |

*Resultados numéricos completos y tablas comparativas en los notebooks del repositorio.*

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Orquestación | Python 3.8+, notebooks Jupyter |
| Motores evaluados | pandas, polars, datatable |
| Calidad | pytest (harness), estructura `src/` + `tests/` |

## 📂 Project Structure

```
.
├── src/
│   ├── benchmarks.py      # Suite de benchmarks
│   └── utils.py           # Utilidades del harness
├── notebooks/
│   ├── 01_basic_operations.ipynb
│   ├── 02_advanced-operations-notebook.ipynb
│   └── 03_memory-comparison-notebook.ipynb
├── data/
│   ├── sample_data.csv
│   └── sample_large.csv
├── tests/test_benchmarks.py
├── requirements.txt, setup.py
└── LICENSE
```

## 🚀 Quick Start

```bash
git clone https://github.com/jordanvt18/python-data-processing-benchmark
cd python-data-processing-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Ejecutar tests del harness
pytest
# 2. Ejecutar la suite
python -m src.benchmarks
# 3. Explorar notebooks (jupyter lab)
```

**Requisitos:** Python 3.8+, pandas, polars, datatable (ver `requirements.txt`).

## 📈 Monitoring & Governance

- **Reproducibilidad:** hardware y versiones documentados en los notebooks; harness con seed controlada.
- **Extensibilidad:** nueva operación = nueva función en `benchmarks.py` + caso en tests.
- **Uso en decisión:** resultados traducidos a recomendación de stack en el README de cada notebook; evidencia lista para revisión de arquitectura.
