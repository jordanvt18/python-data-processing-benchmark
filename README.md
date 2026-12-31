# Python Data Processing Benchmark

Comparación reproducible de **pandas**, **Polars** y **`data.table` de R**. No se presentan
resultados anteriores como evidencia actual; los notebooks y datos históricos permanecen como
material de referencia.

## Versiones y alcance 2027

Versiones estables comprobadas en los registros oficiales el **2026-12-31**:

| Motor | Versión | Registro |
|---|---:|---|
| pandas | 3.1.2 | [PyPI](https://pypi.org/project/pandas/3.1.2/) |
| Polars | 2.2.0 | [PyPI](https://pypi.org/project/polars/2.2.0/) |
| `data.table` para R | 1.18.6.1 | [CRAN](https://cran.r-project.org/web/packages/data.table/) |
| Python `datatable` | 1.1.0 (2023-12-01) | [PyPI](https://pypi.org/project/datatable/1.1.0/) |

Python `datatable` es un paquete distinto; **no** es la implementación de R y no forma parte de la
comparación principal. Está separado en `requirements-python-datatable-optional.txt`; el release
1.1.0 no publica wheel CPython 3.13.

## Entorno aislado

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-benchmark.txt
.\.venv\Scripts\python -m pip freeze > requirements-benchmark.lock.txt
```

Las dependencias directas del benchmark están fijadas en `requirements-benchmark.txt`. Tras una
instalación exitosa, el comando `pip freeze` genera el lock local de dependencias transitivas. No
cambia Python ni instala paquetes globalmente.
El lock transitivo observado en el entorno local está guardado en
`requirements-benchmark.lock.txt`. Para reproducir R, configure `R_LIBS_USER` a
`.venv/r-library` y asegure `Rscript` 4.4.1 en `PATH`. El script `scripts/benchmark_2027.R`
verifica `data.table` 1.18.6.1 y lee `category` y `event_time` como texto en ambas rutas de lectura.
No instale el paquete Python `datatable` para satisfacer ese requisito.

## Uso y metodología

Primero ejecute el smoke test (256 filas deterministas, esquema/nulls y equivalencia de salidas):

```powershell
.\.venv\Scripts\python benchmark_2027.py --smoke
.\.venv\Scripts\python -m pytest -q
```

Después, por separado, ejecute el dataset público existente del repositorio (predeterminado) o un
dataset sintético reproducible:

```powershell
.\.venv\Scripts\python benchmark_2027.py
.\.venv\Scripts\python benchmark_2027.py --synthetic-rows 1000000 --seed 2027
```

Cada ejecución usa 7 repeticiones alternadas como mínimo, un calentamiento, 1 y 4 threads, mide
lectura/escritura CSV separadas del cómputo, y compara join many-to-one, filtro+agregación, sort y
pipeline end-to-end. No se incluye Parquet: el entorno R/Arrow común no está verificado. Antes de una
ejecución real se comprueban RAM disponible y carga CPU; se aborta en caso de memoria insuficiente o
carga concurrente alta. RSS es el pico absoluto del proceso y sus descendientes, muestreado cada 10 ms; incluye el entorno de ejecución y no representa memoria incremental de la operación. Los límites de hilos no garantizan paralelismo de cada operación. El reloj de R tiene resolución más gruesa en Windows; se presentan medianas e IQR, no mejoras universales.

Las salidas se guardan en una carpeta nueva bajo `results/2027/`: observaciones CSV, metadatos y
resúmenes JSON, figura SVG con mediana e IQR y `actions.log`. Las columnas, tipos, cardinalidad,
nulls y salidas de cada operación se validan antes de medir; los floats usan tolerancia relativa y
absoluta de `1e-9`. Solo se comparan los motores que ejecutaron con el mismo esquema y dataset; no se
declara ganador de antemano.
El modo de benchmark rechaza pandas/Polars distintos de 3.1.2/2.2.0 para evitar resultados con
versiones no fijadas; `--smoke` sí puede validar el harness con versiones ya instaladas.

## Estado de validación local

Checkout de trabajo basado en `origin/main` `30d8fbd`. Entorno local verificado: Python 3.13.5,
pandas 3.1.2, Polars 2.2.0, R 4.4.1 y `data.table` 1.18.6.1 desde `.venv/r-library`. La regresión
inicial de R que transformaba timestamps a UTC está corregida y probada. La puerta de recursos ahora
ignora exclusivamente PID 0 de Windows (`System Idle Process`); conserva el límite de memoria,
el límite de CPU del sistema y el control de procesos reales. El RSS de R suma lanzador y
descendientes porque `Rscript.exe` crea el proceso que ejecuta R.

`python -m pytest -q`: **9 passed**. El smoke validó las seis operaciones en pandas, Polars y R
`data.table` con 1 y 4 threads. La corrida medida usó `data/sample_large.csv` (1,000,000 filas,
55,521,353 bytes), 7 repeticiones alternadas y 1 calentamiento, en Windows 11 x64, Intel Family 6
Model 154, 20 logical CPUs, Python 3.13.5, pandas 3.1.2, Polars 2.2.0, R 4.4.1 y data.table 1.18.6.1.
Al pasar la puerta: 3.06 GiB RAM disponible, 5.5% CPU total y ningún proceso real por encima del
umbral. Los intervalos son Q1–Q3; las tablas completas, RSS, datos crudos y figura SVG están en
[`results/2027/20261231T165240017664/`](results/2027/20261231T165240017664/).

Mediana en segundos (Q1–Q3), dataset real:

| Operación | pandas 1T | pandas 4T | Polars 1T | Polars 4T | R data.table 1T | R data.table 4T |
|---|---:|---:|---:|---:|---:|---:|
| CSV read | 0.286 (0.282–0.402) | 0.431 (0.353–0.498) | 0.138 (0.132–0.171) | 0.081 (0.078–0.097) | 0.420 (0.410–0.750) | 0.460 (0.390–0.540) |
| CSV write | 2.347 (2.312–2.851) | 3.279 (2.669–4.293) | 0.197 (0.192–0.249) | 0.094 (0.070–0.120) | 0.170 (0.170–0.180) | 0.090 (0.070–0.115) |
| Filter + aggregate | 0.045 (0.043–0.065) | 0.064 (0.052–0.081) | 0.024 (0.021–0.026) | 0.012 (0.010–0.014) | 0.160 (0.155–0.215) | 0.260 (0.180–0.280) |
| Join | 0.069 (0.062–0.074) | 0.090 (0.074–0.092) | 0.050 (0.048–0.058) | 0.037 (0.032–0.040) | 0.290 (0.265–0.315) | 0.310 (0.275–0.380) |
| Pipeline | 0.077 (0.074–0.117) | 0.111 (0.101–0.131) | 0.031 (0.030–0.036) | 0.026 (0.021–0.027) | 0.300 (0.275–0.435) | 0.400 (0.335–0.465) |
| Sort | 0.237 (0.217–0.256) | 0.339 (0.334–0.391) | 0.125 (0.119–0.143) | 0.084 (0.074–0.112) | 0.380 (0.330–0.385) | 0.420 (0.340–0.515) |

Las salidas de las seis operaciones se validaron entre los tres motores; joins preservaron un millón
de filas y agregaciones produjeron cuatro grupos. Una corrida preliminar se descartó de la publicación porque el RSS de R subestimó memoria al medir solo el lanzador. La tabla usa exclusivamente la corrida corregida. Sin conclusión universal de ganador; las diferencias de escalado y los intervalos dependen de la operación. Consulte los artefactos y el registro de la corrida publicada.

Los datos existentes `data/sample_data.csv` y `data/sample_large.csv` no se sobrescriben. Los
resultados anteriores en notebooks se consideran históricos y no se combinan con esta ejecución.
