"""Limpieza, transformación estacionaria y pruebas ADF/KPSS preservando el ragged-edge."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_INPUT_PATH = ROOT_DIR / "data" / "raw" / "macro_peru_raw.csv"
PROCESSED_OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "macro_clean.csv"

YOY_SERIES_MAP: dict[str, str] = {
    "cobre_lme": "cobre_var12m",
    "pbi_idx": "pbi_var12m",
    "ipc_idx": "ipc_var12m",
    "tipo_cambio": "tipo_cambio_var12m",
    "electricidad_gwh": "electricidad_var12m",
}

FINAL_COLUMN_ORDER: list[str] = [
    "cobre_var12m",
    "pbi_var12m",
    "ipc_var12m",
    "tipo_cambio_var12m",
    "tasa_ref",
    "tasa_ref_diff",
    "electricidad_var12m",
    "cemento_var12m",
]


def transform_series(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aplica variaciones interanuales (12m), diferencias de tasa y recorta arranque inicial."""
    transformed = pd.DataFrame(index=raw_df.index)

    for src_col, dst_col in YOY_SERIES_MAP.items():
        # Cálculo explícito sin forward-fill para preservar los NaN del ragged-edge.
        transformed[dst_col] = (raw_df[src_col] / raw_df[src_col].shift(12) - 1.0) * 100.0

    transformed["cemento_var12m"] = raw_df["cemento_var12m"]
    transformed["tasa_ref"] = raw_df["tasa_ref"]
    transformed["tasa_ref_diff"] = raw_df["tasa_ref"].diff()

    # Eliminar únicamente las 12 observaciones iniciales perdidas por la variación a 12 meses.
    clean_df = transformed.iloc[12:].copy()
    clean_df = clean_df[FINAL_COLUMN_ORDER]
    clean_df.index.name = "date"
    return clean_df


def run_stationarity_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Ejecuta ADF y KPSS sobre cada serie (sin NaN finales) y resume resultados."""
    rows: list[dict[str, object]] = []

    for col in df.columns:
        series = df[col].dropna()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=InterpolationWarning)
            warnings.simplefilter("ignore", category=FutureWarning)
            adf_stat, adf_pval, adf_lags, nobs, _, _ = adfuller(series, autolag="AIC")
            kpss_stat, kpss_pval, kpss_lags, _ = kpss(series, regression="c", nlags="auto")

        adf_stationary = adf_pval < 0.05
        kpss_stationary = kpss_pval >= 0.05

        if adf_stationary and kpss_stationary:
            verdict = "Estacionaria (ADF y KPSS)"
        elif adf_stationary and not kpss_stationary:
            verdict = "Ambigua (ADF sí / KPSS no)"
        elif not adf_stationary and kpss_stationary:
            verdict = "Ambigua (ADF no / KPSS sí)"
        else:
            verdict = "No estacionaria (raíz unitaria)"

        rows.append(
            {
                "serie": col,
                "nobs": int(nobs),
                "adf_stat": round(float(adf_stat), 4),
                "adf_pval": round(float(adf_pval), 4),
                "adf_lags": int(adf_lags),
                "kpss_stat": round(float(kpss_stat), 4),
                "kpss_pval": round(float(kpss_pval), 4),
                "kpss_lags": int(kpss_lags),
                "conclusion": verdict,
            }
        )

    return pd.DataFrame(rows)


def main() -> int:
    """Lee datos crudos, transforma, valida estacionariedad y guarda el CSV limpio."""
    if not RAW_INPUT_PATH.exists():
        print(f"[ERROR] No existe el archivo de entrada: {RAW_INPUT_PATH}", file=sys.stderr)
        return 1

    raw_df = pd.read_csv(RAW_INPUT_PATH, parse_dates=["date"], index_col="date").sort_index()
    clean_df = transform_series(raw_df)
    tests_df = run_stationarity_tests(clean_df)

    PROCESSED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(PROCESSED_OUTPUT_PATH, date_format="%Y-%m-%d")

    print(f"Archivo procesado guardado: {PROCESSED_OUTPUT_PATH}")
    print(
        f"Rango de fechas: {clean_df.index.min().strftime('%Y-%m-%d')} -> "
        f"{clean_df.index.max().strftime('%Y-%m-%d')} ({len(clean_df)} meses)"
    )

    print("\nPruebas de raíz unitaria / estacionariedad (H0 ADF: raíz unitaria | H0 KPSS: estacionaria):")
    print(tests_df.to_string(index=False))

    tasa_verdict = tests_df.loc[tests_df["serie"] == "tasa_ref", "conclusion"].iloc[0]
    diff_verdict = tests_df.loc[tests_df["serie"] == "tasa_ref_diff", "conclusion"].iloc[0]
    print(f"\nComparación Tasa de Referencia -> niveles: [{tasa_verdict}] | 1ra dif.: [{diff_verdict}]")

    print("\nVerificación de ragged-edge (últimas 5 filas):")
    print(clean_df.tail(5).to_string())

    missing_summary = clean_df.isna().sum()
    print("\nConteo total de NaNs por columna tras recorte inicial:")
    for col, count in missing_summary.items():
        print(f"  - {col:<20}: {int(count)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
