"""Descarga series macroeconómicas e indicadores adelantados desde la API del BCRP."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BCRP_API_BASE = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api"
START_PERIOD = "2010-1"

# Orden económico de Cholesky para el bloque macro (más exógeno -> más endógeno)
# seguido de los indicadores adelantados mensuales de coyuntura.
BCRP_SERIES: dict[str, dict[str, str]] = {
    "cobre_lme": {
        "code": "PN01652XM",
        "description": "Cobre LME (centavos US$/lb, promedio)",
    },
    "pbi_idx": {
        "code": "PN01770AM",
        "description": "PBI mensual (índice 2007 = 100)",
    },
    "ipc_idx": {
        "code": "PN38705PM",
        "description": "IPC Lima Metropolitana (índice Dic.2021 = 100)",
    },
    "tipo_cambio": {
        "code": "PN01207PM",
        "description": "Tipo de cambio interbancario promedio (S/ por US$)",
    },
    "tasa_ref": {
        "code": "PD04722MM",
        "description": "Tasa de referencia de política monetaria (%)",
    },
    "electricidad_gwh": {
        "code": "PD37966AM",
        "description": "Producción de electricidad (GWh)",
    },
    "cemento_var12m": {
        "code": "PD37967GM",
        "description": "Consumo interno de cemento (var. % 12 meses)",
    },
}

SPANISH_MONTHS: dict[str, int] = {
    "Ene": 1,
    "Feb": 2,
    "Mar": 3,
    "Abr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Ago": 8,
    "Sep": 9,
    "Set": 9,
    "Oct": 10,
    "Nov": 11,
    "Dic": 12,
}

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_OUTPUT_PATH = ROOT_DIR / "data" / "raw" / "macro_peru_raw.csv"


def build_http_session(retries: int = 3, backoff_factor: float = 0.5) -> requests.Session:
    """Crea una sesión HTTP con reintentos ante fallos transitorios de red."""
    retry_strategy = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session = requests.Session()
    session.headers.update({"User-Agent": "peru-macro-nowcast/1.0"})
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def parse_bcrp_month(label: str) -> str:
    """Convierte etiquetas mensuales del BCRP (ej. 'Ene.2010') a 'YYYY-MM-DD'."""
    parts = label.strip().split(".")
    if len(parts) != 2:
        raise ValueError(f"Formato de fecha BCRP no reconocido: {label!r}")

    month_abbr, year_str = parts[0].capitalize(), parts[1]
    if month_abbr not in SPANISH_MONTHS:
        raise ValueError(f"Mes en español no reconocido: {month_abbr!r} ({label!r})")

    month = SPANISH_MONTHS[month_abbr]
    year = int(year_str)
    return f"{year:04d}-{month:02d}-01"


def fetch_single_series(
    session: requests.Session,
    series_code: str,
    col_name: str,
    start_period: str,
    end_period: str,
    timeout: int = 30,
) -> pd.Series:
    """Descarga una serie individual del BCRP para evitar reordenamientos de la API."""
    url = f"{BCRP_API_BASE}/{series_code}/json/{start_period}/{end_period}"
    response = session.get(url, timeout=timeout)
    response.raise_for_status()

    payload: dict[str, Any] = response.json()
    periods = payload.get("periods", [])
    if not periods:
        raise ValueError(f"La serie {series_code} ({col_name}) no devolvió observaciones.")

    records: dict[str, float | None] = {}
    for entry in periods:
        iso_date = parse_bcrp_month(entry["name"])
        raw_val = entry["values"][0]
        records[iso_date] = pd.to_numeric(raw_val, errors="coerce")

    series = pd.Series(records, name=col_name, dtype="float64")
    series.index = pd.to_datetime(series.index)
    return series.sort_index()


def fetch_all_series(
    start_period: str = START_PERIOD,
    end_period: str | None = None,
) -> pd.DataFrame:
    """Descarga y combina todas las series configuradas conservando el ragged-edge."""
    if end_period is None:
        now = datetime.now()
        end_period = f"{now.year}-{now.month}"

    session = build_http_session()
    collected: list[pd.Series] = []

    for col_name, meta in BCRP_SERIES.items():
        code = meta["code"]
        try:
            series = fetch_single_series(
                session=session,
                series_code=code,
                col_name=col_name,
                start_period=start_period,
                end_period=end_period,
            )
            collected.append(series)
        except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
            raise RuntimeError(
                f"Error descargando {col_name} ({code}) desde la API del BCRP: {exc}"
            ) from exc

    df = pd.concat(collected, axis=1).sort_index()
    df.index.name = "date"
    return df


def main() -> int:
    """Ejecuta la extracción, guarda el CSV crudo e imprime un resumen de validación."""
    try:
        df = fetch_all_series()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    RAW_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_OUTPUT_PATH, date_format="%Y-%m-%d")

    print(f"Archivo guardado: {RAW_OUTPUT_PATH}")
    print(f"Rango de fechas : {df.index.min().strftime('%Y-%m-%d')} -> {df.index.max().strftime('%Y-%m-%d')}")
    print(f"Observaciones   : {len(df)} meses x {df.shape[1]} series\n")

    print("Resumen de cobertura y rezago de publicación (ragged-edge):")
    for col in df.columns:
        last_valid = df[col].last_valid_index()
        last_str = last_valid.strftime("%Y-%m-%d") if last_valid is not None else "N/A"
        n_missing = int(df[col].isna().sum())
        print(
            f"  - {col:<16} ({BCRP_SERIES[col]['code']}): "
            f"último dato={last_str}, NaNs={n_missing}"
        )

    print("\nÚltimas 6 filas:")
    print(df.tail(6).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
