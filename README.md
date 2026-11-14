# Monitor Macroeconómico y Nowcasting del Perú (`peru-macro-nowcast`)

Pipeline econométrico automatizado para el seguimiento en tiempo real de la economía peruana a partir de la API pública del **Banco Central de Reserva del Perú (BCRP)**. Combina un **Modelo de Factores Dinámicos (DFM)** para hacer *nowcasting* del PBI mensual aprovechando el rezago de publicación (*ragged-edge*), un **VAR estructural (Cholesky)** para analizar transmisión de shocks de política monetaria y externos, un **SARIMAX** especializado para inflación y una validación *out-of-sample* tipo *rolling-window* frente a benchmarks clásicos.

---

## Arquitectura del Pipeline

```text
peru-macro-nowcast/
├── .github/workflows/
│   └── update_monitor.yml      # Ejecución automática mensual (día 16, 12:00 UTC)
├── data/
│   ├── raw/
│   │   └── macro_peru_raw.csv  # Series crudas extraídas desde la API del BCRP
│   └── processed/
│       └── macro_clean.csv     # Series estacionarias (preservando ragged-edge final)
├── src/
│   ├── 01_fetch_bcrp.py        # Extracción robusta serie por serie (JSON -> CSV)
│   ├── 02_clean_transform.py   # Variaciones 12m, 1ra dif. y pruebas ADF / KPSS
│   ├── 03_model_nowcast.py     # DFM + VAR/IRF + SARIMAX + Rolling-Window 24m
│   └── 04_plot_dashboard.py    # Visualizaciones ejecutivas en 300 DPI
├── output/
│   ├── figures/                # 4 paneles PNG publicados en este README
│   ├── nowcast_pbi.csv         # Factor latente y nowcast del PBI (DFM ganador)
│   ├── var_forecast.csv        # Proyección VAR estructural a 6 meses (IC 95%)
│   ├── var_timely_forecast.csv # Proyección VAR oportuno (4 series sin rezago, IC 95%)
│   ├── irf_results.csv         # Funciones Impulso-Respuesta ortogonalizadas (12m)
│   ├── sarimax_ipc.csv         # Proyección SARIMAX de inflación a 6 meses (IC 95%)
│   ├── backtest_predictions.csv# Serie real vs predicciones h=1 (rolling 24 meses)
│   └── model_evaluation.csv    # RMSE, Diebold-Mariano (HLN) y Ljung-Box (h=0, h=1, h=3)
└── requirements.txt
```

---

## Series del BCRP y Tratamiento Econométrico

Muestra completa de estimación: **enero 2011 – octubre 2026** (`190` observaciones mensuales tras el cálculo de variaciones interanuales sobre los datos crudos desde `2010-01`).

| Variable | Código BCRP | Transformación | ADF (p-val) | KPSS (p-val) | Rol en el sistema |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `cobre_var12m` | `PN01652XM` | Var. % interanual | 0.0408 | 0.1000 | Bloque VAR (#1 Cholesky), DFM, SARIMAX |
| `pbi_var12m` | `PN01770AM` | Var. % interanual | 0.0035 | 0.1000 | Objetivo Nowcast DFM, Bloque VAR (#2) |
| `ipc_var12m` | `PN38705PM` | Var. % interanual | 0.0521 | 0.1000 | Objetivo SARIMAX, Bloque VAR (#3) |
| `tipo_cambio_var12m` | `PN01207PM` | Var. % interanual | 0.0708 | 0.1000 | Bloque VAR (#4), DFM, SARIMAX |
| `tasa_ref` | `PD04722MM` | Niveles (%) | 0.0240 | 0.1000 | Bloque VAR (#5 Cholesky) |
| `electricidad_var12m` | `PD37966AM` | Var. % interanual | 0.0010 | 0.1000 | Indicador adelantado en DFM |
| `cemento_var12m` | `PD37967GM` | Var. % 12m (origen BCRP) | 0.0000 | 0.1000 | Indicador adelantado en DFM |

---

## Metodología Econométrica

1. **Nowcasting del PBI (`DynamicFactor`, competencia `DFM-1F` vs. `DFM-2F`, Bloque 1):**
   - Compiten automáticamente dos especificaciones con dinámica factorial $AR(2)$ vía Filtro y Suavizador de Kalman sobre 5 variables estandarizadas (`pbi_var12m`, `electricidad_var12m`, `cemento_var12m`, `cobre_var12m`, `tipo_cambio_var12m`):
     - **`DFM-1F`:** 1 factor común latente (`k_factors=1, factor_order=2`).
     - **`DFM-2F`:** 2 factores desacoplados con restricciones en los *factor loadings* (`fit_constrained`), donde el **Factor 1** carga exclusivamente actividad física (`pbi_var12m`, `electricidad_var12m`, `cemento_var12m`) y el **Factor 2** carga exclusivamente condiciones externas (`cobre_var12m`, `tipo_cambio_var12m`).
   - **Selección automática:** el pipeline elige al ganador con menor RMSE en la evaluación *rolling-window* (`h=0` / `h=1`; en la corrida actual gana **`DFM-1F`**) para generar `output/nowcast_pbi.csv`.
   - **Control de anomalías COVID-19:** únicamente para la estimación de los *factor loadings* y parámetros del DFM, el tramo `2020-03` a `2021-05` se neutraliza mediante interpolación lineal interior (sin alterar `macro_clean.csv` ni el VAR), evitando el sesgo del rebote estadístico de 2021.
   - Aprovecha el *ragged-edge* natural de publicación: cuando `pbi_var12m`, `electricidad_var12m` y `cemento_var12m` cierran en `2026-08-01`, el suavizador incorpora las observaciones financieras y de commodities ya publicadas hasta `2026-10-01`.
2. **Dinámica Macro y Shocks (`VAR`, Bloque 2):**
   - **VAR(2) estructural** (rezago seleccionado por BIC con `maxlags=6`) sobre la muestra completa balanceada (`2011-01` a `2026-08`), con identificación de Cholesky en orden de exogeneidad económica para una economía pequeña y abierta:
     `Cobre → PBI → IPC → Tipo de Cambio → Tasa de Referencia`.
   - Extrae pronósticos a 6 meses (IC 95%) e IRF ortogonalizadas a 12 meses con bandas Monte Carlo al 95% (500 réplicas).
   - **VAR(2) oportuno (`var_timely_forecast.csv`):** sistema auxiliar sin rezago de actividad (`cobre_var12m`, `ipc_var12m`, `tipo_cambio_var12m`, `tasa_ref`) estimado hasta la última observación real de las series oportunas (`2026-10-01`) para anclar las proyecciones de tipo de cambio y tasa de referencia estrictamente desde su último dato real observado.
3. **Inflación con Pass-Through (`SARIMAX`, Bloque 3):**
   - Modelo `SARIMAX(1, 0, 1)×(1, 0, 0, 12)` para `ipc_var12m`, incorporando rezagos 1 y 2 de `tipo_cambio_var12m` y `cobre_var12m` proyectados fuera de muestra con el sistema VAR oportuno (sin *data leakage*).
4. **Validación Out-of-Sample y Diagnóstico Estadístico (`Rolling-Window 24m`, Bloque 4):**
   - Evaluación recursiva sobre los últimos 24 meses (`2024-09` a `2026-08`) en horizontes $h=1$ y $h=3$ para `DFM-1F`, `DFM-2F`, `VAR`, `SARIMAX`, `AR(1)` y `Random Walk`, además de una simulación realista **Nowcast ($h=0$)** que oculta `pbi_var12m` en el mes $t$ manteniendo observados electricidad, cemento, cobre y tipo de cambio contemporáneos de $t$.
   - Construye un **Forecast Combination** (promedio simple de los modelos estructurales/econométricos: `(DFM ganador + VAR)/2` en PBI y `(SARIMAX + VAR)/2` en IPC).
   - Evalúa significancia predictiva frente al *Random Walk* mediante el **Test de Diebold-Mariano** con corrección de muestra finita de Harvey-Leybourne-Newbold (1997) y audita si los errores a `h=1` son ruido blanco mediante el **Test de Ljung-Box** (`lags=6`).

---

## Resultados Principales

### 1. Panel Macroeconómico, Nowcast y Proyecciones

![Panel Macroeconómico](output/figures/01_macro_dashboard.png)

| Indicador | Modelo | Último dato observado | Proyección / Nowcast más reciente | IC 95% |
| :--- | :--- | :---: | :---: | :---: |
| **PBI mensual (var. % 12m)** | DFM-1F (ganador Kalman) | `3.23%` (`2026-08`) | `4.83%` (`2026-09`) / `5.21%` (`2026-10`) | `[1.39%, 8.27%]` / `[1.03%, 9.40%]` |
| **PBI mensual (var. % 12m)** | VAR(2) estructural | `3.23%` (`2026-08`) | `5.42%` (`2026-09`) → `5.86%` (`2027-02`) | `[-9.43%, 21.16%]` (`2027-02`) |
| **Inflación IPC (var. % 12m)** | SARIMAX | `5.25%` (`2026-10`) | `5.39%` (`2026-11`) → `4.19%` (`2027-04`) | `[2.24%, 6.13%]` (`2027-04`) |

### 2. Transmisión de Shocks Estructurales (IRF)

![Funciones Impulso-Respuesta](output/figures/02_irf_shocks.png)

### 3. Evaluación Out-of-Sample frente a Benchmarks

![RMSE Relativo al Random Walk](output/figures/03_rmse_benchmark.png)

![Backtest Out-of-Sample Real vs Pronóstico](output/figures/04_backtest_real_vs_forecast.png)

#### Diagnóstico Estadístico del Backtesting (`2024-09` – `2026-08`, `n = 24`)

*Nota: `DM stat < 0` indica menor error cuadrático medio que el Random Walk (corrección HLN); `Ljung-Box p-val > 0.05` confirma errores de pronóstico tipo ruido blanco en `h=1`.*

| Variable | Modelo | RMSE (`h=0` / `h=1` / `h=3`) | Rel. RW (`h=1` / `h=3`) | DM `h=1` (p-val) | DM `h=3` (p-val) | Ljung-Box `h=1` (p-val) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `pbi_var12m` | **Nowcast DFM-1F (h=0)** | **1.5737** / — / — | 1.063 (vs RW `h=1`) | 0.345 (0.7333) | — | 0.0029 |
| `pbi_var12m` | **Nowcast DFM-2F (h=0)** | 1.6626 / — / — | 1.123 (vs RW `h=1`) | 0.686 (0.4993) | — | 0.0012 |
| `pbi_var12m` | **DFM-1F (Ganador)** | — / **1.3220** / **1.1832** | **0.893** / **0.843** | -1.591 (0.1252) | -1.198 (0.2433) | 0.0107 |
| `pbi_var12m` | **DFM-2F** | — / 1.4082 / 1.3792 | 0.951 / 0.983 | -0.596 (0.5571) | -0.090 (0.9290) | 0.0498 |
| `pbi_var12m` | **VAR(2)** | — / 2.1187 / 1.8897 | 1.431 / 1.347 | 2.424 (0.0236) | 2.479 (0.0210) | 0.0306 |
| `pbi_var12m` | **Forecast Combination** | — / 1.6096 / 1.3275 | 1.087 / 0.946 | 0.872 (0.3924) | -0.478 (0.6369) | 0.0073 |
| `pbi_var12m` | **AR(1)** | — / 1.3339 / **1.0843** | **0.901** / **0.773** | **-3.187** (0.0041) | **-2.246** (0.0346) | 0.0045 |
| `pbi_var12m` | **Random Walk** | — / 1.4802 / 1.4029 | 1.000 / 1.000 | — | — | 0.0040 |
| `ipc_var12m` | **SARIMAX** | — / **0.3778** / 0.8605 | **0.916** / 1.021 | -0.958 (0.3482) | 0.205 (0.8391) | **0.7576** |
| `ipc_var12m` | **VAR(2)** | — / 0.4057 / 0.8681 | 0.984 / 1.030 | -0.498 (0.6235) | 0.718 (0.4798) | **0.7226** |
| `ipc_var12m` | **Forecast Combination** | — / 0.3816 / **0.8196** | **0.925** / **0.972** | -1.421 (0.1687) | -0.998 (0.3287) | **0.8452** |
| `ipc_var12m` | **AR(1)** | — / 0.4090 / 0.8247 | 0.992 / 0.978 | -0.634 (0.5324) | -0.656 (0.5184) | **0.6687** |
| `ipc_var12m` | **Random Walk** | — / 0.4123 / 0.8430 | 1.000 / 1.000 | — | — | **0.7086** |
| `cobre_var12m` | **VAR / AR(1) / RW** | — / 8.308 / 7.800 / **7.544** (`h=1`) | 1.101 / 1.294 (VAR) | 1.017 (0.3197) | 2.271 (0.0328) | **0.1325** (VAR) |
| `tipo_cambio_var12m` | **VAR / AR(1) / RW** | — / 2.055 / 1.846 / **1.816** (`h=1`) | 1.132 / 1.216 (VAR) | 1.877 (0.0733) | 1.360 (0.1869) | **0.2246** (VAR) |
| `tasa_ref` | **VAR / AR(1) / RW** | — / 0.129 / 0.116 / **0.114** (`h=1`) | 1.128 / 1.166 (VAR) | 0.646 (0.5245) | 0.566 (0.5770) | 0.0000 (VAR) |

- **Competencia `DFM-1F` vs. `DFM-2F`:** el modelo de 1 factor común (**`DFM-1F`**) supera al de 2 factores desacoplados (**`DFM-2F`**) en todos los horizontes evaluados (`h=0`: `1.5737` vs `1.6626`; `h=1`: `1.3220` vs `1.4082`; `h=3`: `1.1832` vs `1.3792`), por lo que el pipeline selecciona automáticamente a **`DFM-1F`** para generar el *nowcast* final de PBI (`4.83%` en `2026-09` y `5.21%` en `2026-10`), mientras mantiene el control COVID-19 (`2020-03`–`2021-05`) que reduce el RMSE `h=1` frente al **AR(1)** (`1.3339`) y al **Random Walk** (`1.4802`, `-10.7%`).
- **Inflación (`ipc_var12m`):** a `h=1`, **SARIMAX** (`RMSE = 0.3778`) es el mejor modelo individual (**-8.4%** vs Random Walk), y a `h=3` el **Forecast Combination (SARIMAX + VAR)** (`RMSE = 0.8196`) supera a todos los modelos individuales y benchmarks; además, todos los modelos de inflación pasan el test de **Ljung-Box** (`p > 0.66`), confirmando errores de ruido blanco.
- **Series financieras y commodities:** el Random Walk mantiene el menor RMSE en `cobre_var12m`, `tipo_cambio_var12m` y `tasa_ref`, consistente con la dinámica de caminata aleatoria en mercados financieros.

---

## Replicación Local

```bash
git clone <url-del-repositorio>
cd peru-macro-nowcast
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/01_fetch_bcrp.py
python src/02_clean_transform.py
python src/03_model_nowcast.py
python src/04_plot_dashboard.py
```
