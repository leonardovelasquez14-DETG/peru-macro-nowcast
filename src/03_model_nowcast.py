"""Modelización econométrica híbrida (DFM, VAR, SARIMAX) y validación rolling-window."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_INPUT_PATH = ROOT_DIR / "data" / "processed" / "macro_clean.csv"
OUTPUT_DIR = ROOT_DIR / "output"

DFM_COLS: list[str] = [
    "pbi_var12m",
    "electricidad_var12m",
    "cemento_var12m",
    "cobre_var12m",
    "tipo_cambio_var12m",
]

# Orden estricto de exogeneidad de Cholesky (más exógeno -> más endógeno)
VAR_COLS: list[str] = [
    "cobre_var12m",
    "pbi_var12m",
    "ipc_var12m",
    "tipo_cambio_var12m",
    "tasa_ref",
]

# Subsistema VAR oportuno (variables publicadas sin rezago de actividad real)
TIMELY_VAR_COLS: list[str] = [
    "cobre_var12m",
    "ipc_var12m",
    "tipo_cambio_var12m",
    "tasa_ref",
]

SARIMAX_EXOG_VARS: list[str] = ["tipo_cambio_var12m", "cobre_var12m"]
SARIMAX_ORDER = (1, 0, 1)
SARIMAX_SEASONAL_ORDER = (1, 0, 0, 12)


COVID_START = "2020-03-01"
COVID_END = "2021-05-01"

# Restricciones de bloques para DFM-2F:
# Factor 1 (actividad física): PBI, Electricidad, Cemento
# Factor 2 (condiciones externas): Cobre, Tipo de Cambio
DFM_2F_CONSTRAINTS: dict[str, float] = {
    "loading.f2.pbi_var12m": 0.0,
    "loading.f2.electricidad_var12m": 0.0,
    "loading.f2.cemento_var12m": 0.0,
    "loading.f1.cobre_var12m": 0.0,
    "loading.f1.tipo_cambio_var12m": 0.0,
}


def _prepare_dfm_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Neutraliza anomalías COVID-19 (2020-03 a 2021-05) para DFM sin tocar el ragged-edge."""
    sub = df[DFM_COLS].copy()
    covid_mask = (sub.index >= COVID_START) & (sub.index <= COVID_END)
    if covid_mask.any():
        sub.loc[covid_mask, :] = np.nan
        sub = sub.interpolate(method="linear", limit_area="inside")
    return sub


def _fit_standardized_dfm(
    sub: pd.DataFrame,
    n_factors: int = 1,
    maxiter: int = 300,
) -> tuple[object, pd.Series, pd.Series]:
    """Estandariza (media 0, var 1) y ajusta DynamicFactor (1F libre o 2F desacoplado)."""
    means = sub.mean()
    stds = sub.std(ddof=0)
    sub_std = (sub - means) / stds

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=ValueWarning)
        model = DynamicFactor(sub_std, k_factors=n_factors, factor_order=2)
        if n_factors == 2:
            res = model.fit_constrained(DFM_2F_CONSTRAINTS, disp=False, maxiter=maxiter)
        else:
            res = model.fit(disp=False, maxiter=maxiter)
    return res, means, stds


def fit_dfm_and_nowcast(df: pd.DataFrame, n_factors: int = 1) -> pd.DataFrame:
    """Bloque 1: Estima DFM ganador (1F o 2F) neutralizando COVID y obtiene nowcast del PBI."""
    sub_dfm = _prepare_dfm_sample(df)
    res, means, stds = _fit_standardized_dfm(sub_dfm, n_factors=n_factors, maxiter=300)

    pred_smooth = res.get_prediction(information_set="smoothed")
    mean_std = pred_smooth.predicted_mean["pbi_var12m"]
    ci_std = pred_smooth.conf_int(alpha=0.05)

    pbi_mean = means["pbi_var12m"]
    pbi_std = stds["pbi_var12m"]

    nowcast_series = mean_std * pbi_std + pbi_mean
    lower_95 = ci_std["lower pbi_var12m"] * pbi_std + pbi_mean
    upper_95 = ci_std["upper pbi_var12m"] * pbi_std + pbi_mean

    latent_f1 = pd.Series(res.factors.smoothed[0], index=sub_dfm.index)
    latent_f2 = (
        pd.Series(res.factors.smoothed[1], index=sub_dfm.index)
        if n_factors == 2
        else pd.Series(np.nan, index=sub_dfm.index)
    )

    out = pd.DataFrame(
        {
            "pbi_var12m": df["pbi_var12m"],
            "latent_factor": latent_f1,
            "latent_factor_ext": latent_f2,
            "dfm_nowcast": nowcast_series,
            "dfm_lower_95": lower_95,
            "dfm_upper_95": upper_95,
            "is_nowcast": df["pbi_var12m"].isna(),
            "selected_model": f"DFM-{n_factors}F",
        },
        index=df.index,
    )
    out.index.name = "date"
    return out


def _fit_var_forecast(
    df: pd.DataFrame,
    cols: list[str],
    forecast_steps: int = 6,
    maxlags: int = 6,
) -> tuple[pd.DataFrame, object]:
    """Ajusta un VAR seleccionado por BIC y devuelve pronósticos a h meses con IC 95%."""
    var_df = df[cols].dropna().copy()
    model = VAR(var_df)
    order_selection = model.select_order(maxlags=maxlags)
    optimal_lag = max(1, int(order_selection.bic))
    res = model.fit(optimal_lag)

    fc_mean, fc_lower, fc_upper = res.forecast_interval(
        y=var_df.values[-res.k_ar :],
        steps=forecast_steps,
        alpha=0.05,
    )
    last_date = var_df.index[-1]
    fc_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=forecast_steps,
        freq="MS",
    )

    fc_rows: list[dict[str, object]] = []
    for step_idx, fc_date in enumerate(fc_dates):
        for col_idx, col_name in enumerate(cols):
            fc_rows.append(
                {
                    "date": fc_date.strftime("%Y-%m-%d"),
                    "variable": col_name,
                    "forecast": float(fc_mean[step_idx, col_idx]),
                    "lower_95": float(fc_lower[step_idx, col_idx]),
                    "upper_95": float(fc_upper[step_idx, col_idx]),
                    "var_lags": optimal_lag,
                }
            )
    return pd.DataFrame(fc_rows), res


def fit_var_and_irf(
    df: pd.DataFrame,
    forecast_steps: int = 6,
    irf_horizon: int = 12,
    maxlags: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    """Bloque 2: Estima VAR en orden de Cholesky, pronostica 6m y extrae IRF ortogonalizadas."""
    forecast_df, res = _fit_var_forecast(
        df, cols=VAR_COLS, forecast_steps=forecast_steps, maxlags=maxlags
    )

    irf = res.irf(irf_horizon)
    orth_irfs = irf.orth_irfs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        lo_band, hi_band = irf.errband_mc(
            orth=True,
            repl=500,
            signif=0.05,
            seed=42,
        )

    irf_rows: list[dict[str, object]] = []
    for impulse_var in ("tasa_ref", "cobre_var12m"):
        imp_idx = VAR_COLS.index(impulse_var)
        for resp_idx, resp_var in enumerate(VAR_COLS):
            for h in range(irf_horizon + 1):
                irf_rows.append(
                    {
                        "horizon": h,
                        "impulse": impulse_var,
                        "response": resp_var,
                        "irf": float(orth_irfs[h, resp_idx, imp_idx]),
                        "lower_95": float(lo_band[h, resp_idx, imp_idx]),
                        "upper_95": float(hi_band[h, resp_idx, imp_idx]),
                    }
                )
    irf_df = pd.DataFrame(irf_rows)
    return forecast_df, irf_df, res


def fit_timely_var_forecast(
    df: pd.DataFrame,
    forecast_steps: int = 6,
    maxlags: int = 6,
) -> tuple[pd.DataFrame, object]:
    """Estima VAR auxiliar con las 4 series oportunas cubriendo 6m tras la más reciente."""
    common_end = df[TIMELY_VAR_COLS].dropna().index[-1]
    max_valid = max(
        df[col].last_valid_index()
        for col in TIMELY_VAR_COLS
        if df[col].last_valid_index() is not None
    )
    extra_months = (max_valid.year - common_end.year) * 12 + (max_valid.month - common_end.month)
    return _fit_var_forecast(
        df,
        cols=TIMELY_VAR_COLS,
        forecast_steps=forecast_steps + max(0, extra_months),
        maxlags=maxlags,
    )


def _build_sarimax_exog(df: pd.DataFrame) -> pd.DataFrame:
    """Construye rezagos 1 y 2 de tipo de cambio y cobre para el modelo SARIMAX."""
    return pd.DataFrame(
        {
            "tc_lag1": df["tipo_cambio_var12m"].shift(1),
            "tc_lag2": df["tipo_cambio_var12m"].shift(2),
            "cu_lag1": df["cobre_var12m"].shift(1),
            "cu_lag2": df["cobre_var12m"].shift(2),
        },
        index=df.index,
    )


def _forecast_future_exog(
    history_df: pd.DataFrame,
    steps: int,
    var_res: object | None = None,
) -> pd.DataFrame:
    """Proyecta exógenas futuras sin data leakage usando VAR o AR(2) sobre la historia."""
    hist_exog = history_df[SARIMAX_EXOG_VARS].dropna()
    last_date = hist_exog.index[-1]
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=steps,
        freq="MS",
    )

    if var_res is not None:
        # Si el VAR cierra antes que las series financieras, proyectamos desde su fin
        # y reemplazamos los meses ya observados en hist_exog para aprovechar toda la historia.
        var_end = var_res.model.data.orig_endog.index[-1]
        months_gap = (last_date.year - var_end.year) * 12 + (last_date.month - var_end.month)
        total_var_steps = max(steps, months_gap + steps)
        var_fc = var_res.forecast(var_res.endog[-var_res.k_ar :], steps=total_var_steps)
        var_dates = pd.date_range(
            start=var_end + pd.DateOffset(months=1),
            periods=total_var_steps,
            freq="MS",
        )
        var_cols_used = list(var_res.names)
        var_fc_df = pd.DataFrame(var_fc, index=var_dates, columns=var_cols_used)
        projected = var_fc_df.loc[future_dates, SARIMAX_EXOG_VARS].copy()
    else:
        projected = pd.DataFrame(index=future_dates, columns=SARIMAX_EXOG_VARS, dtype=float)
        for col in SARIMAX_EXOG_VARS:
            ar_res = AutoReg(hist_exog[col], lags=2).fit()
            projected[col] = ar_res.forecast(steps=steps).values

    combined = pd.concat([hist_exog.iloc[-2:], projected])
    exog_future = pd.DataFrame(
        {
            "tc_lag1": combined["tipo_cambio_var12m"].shift(1),
            "tc_lag2": combined["tipo_cambio_var12m"].shift(2),
            "cu_lag1": combined["cobre_var12m"].shift(1),
            "cu_lag2": combined["cobre_var12m"].shift(2),
        },
        index=combined.index,
    ).loc[future_dates]
    return exog_future


def fit_sarimax_ipc(
    df: pd.DataFrame,
    var_res: object,
    forecast_steps: int = 6,
) -> pd.DataFrame:
    """Bloque 3: Estima SARIMAX de inflación con rezagos de tipo de cambio y cobre."""
    ipc_sample = df[["ipc_var12m", *SARIMAX_EXOG_VARS]].dropna().copy()
    exog_in = _build_sarimax_exog(ipc_sample).dropna()
    y_in = ipc_sample.loc[exog_in.index, "ipc_var12m"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=ValueWarning)
        model = SARIMAX(
            y_in,
            exog=exog_in,
            order=SARIMAX_ORDER,
            seasonal_order=SARIMAX_SEASONAL_ORDER,
            trend="c",
        )
        res = model.fit(disp=False, maxiter=300)

    exog_future = _forecast_future_exog(ipc_sample, steps=forecast_steps, var_res=var_res)
    fc_obj = res.get_forecast(steps=forecast_steps, exog=exog_future)
    fc_mean = fc_obj.predicted_mean
    fc_ci = fc_obj.conf_int(alpha=0.05)

    spec_label = f"SARIMAX{SARIMAX_ORDER}x{SARIMAX_SEASONAL_ORDER}"
    out = pd.DataFrame(
        {
            "date": fc_mean.index.strftime("%Y-%m-%d"),
            "forecast": fc_mean.values,
            "lower_95": fc_ci.iloc[:, 0].values,
            "upper_95": fc_ci.iloc[:, 1].values,
            "model_spec": spec_label,
        }
    )
    return out


def _dfm_forecast_h(train_df: pd.DataFrame, horizon: int, n_factors: int = 1) -> float:
    """Ajusta DynamicFactor (1F o 2F, COVID neutralizado) y predice a horizonte h."""
    sub = _prepare_dfm_sample(train_df).dropna().copy()
    res, means, stds = _fit_standardized_dfm(sub, n_factors=n_factors, maxiter=250)

    fc_std = res.forecast(steps=horizon)
    val_std = float(fc_std["pbi_var12m"].iloc[horizon - 1])
    return val_std * float(stds["pbi_var12m"]) + float(means["pbi_var12m"])


def _dfm_nowcast_h0(
    window_df: pd.DataFrame,
    target_date: pd.Timestamp,
    n_factors: int = 1,
) -> float:
    """Simula ragged-edge h=0 ocultando PBI en t con indicadores físicos y externos de t."""
    sub = _prepare_dfm_sample(window_df).copy()
    sub.loc[target_date, "pbi_var12m"] = np.nan
    res, means, stds = _fit_standardized_dfm(sub, n_factors=n_factors, maxiter=250)

    pred_smooth = res.get_prediction(information_set="smoothed")
    val_std = float(pred_smooth.predicted_mean.loc[target_date, "pbi_var12m"])
    return val_std * float(stds["pbi_var12m"]) + float(means["pbi_var12m"])


def _sarimax_forecast_h(train_df: pd.DataFrame, horizon: int) -> float:
    """Ajusta SARIMAX de IPC solo hasta el origen y predice a horizonte h sin leakage."""
    sample = train_df[["ipc_var12m", *SARIMAX_EXOG_VARS]].dropna().copy()
    exog_in = _build_sarimax_exog(sample).dropna()
    y_in = sample.loc[exog_in.index, "ipc_var12m"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=ValueWarning)
        res = SARIMAX(
            y_in,
            exog=exog_in,
            order=SARIMAX_ORDER,
            seasonal_order=SARIMAX_SEASONAL_ORDER,
            trend="c",
        ).fit(disp=False, maxiter=250)

    exog_future = _forecast_future_exog(sample, steps=horizon, var_res=None)
    fc = res.get_forecast(steps=horizon, exog=exog_future).predicted_mean
    return float(fc.iloc[horizon - 1])


def _ar1_forecast_h(series: pd.Series, horizon: int) -> float:
    """Pronóstico benchmark AR(1) a horizonte h."""
    res = AutoReg(series, lags=1).fit()
    return float(res.forecast(steps=horizon).iloc[horizon - 1])


def diebold_mariano_test(
    errors_model: np.ndarray,
    errors_bench: np.ndarray,
    horizon: int,
) -> tuple[float, float]:
    """Test de Diebold-Mariano con corrección HLN (1997) para muestra finita."""
    d = errors_model**2 - errors_bench**2
    t_len = len(d)
    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    gamma0 = float(np.dot(d_centered, d_centered) / t_len)
    var_lr = gamma0
    for k in range(1, horizon):
        weight = 1.0 - k / horizon
        gamma_k = float(np.dot(d_centered[k:], d_centered[:-k]) / t_len)
        var_lr += 2.0 * weight * gamma_k

    # Piso numérico en caso de estimación HAC negativa en muestra pequeña
    if var_lr <= 1e-12:
        var_lr = max(gamma0, 1e-12)

    dm_raw = d_mean / np.sqrt(var_lr / t_len)
    hln_factor = np.sqrt((t_len + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / t_len) / t_len)
    dm_stat = float(dm_raw * hln_factor)
    p_val = float(2.0 * student_t.sf(abs(dm_stat), df=t_len - 1))
    return dm_stat, p_val


def ljung_box_test(errors: np.ndarray, lags: int = 6) -> tuple[float, float]:
    """Test de Ljung-Box sobre errores h=1 para verificar ruido blanco (H0: sin autocorrelación)."""
    res = acorr_ljungbox(errors, lags=[lags], return_df=True)
    return float(res["lb_stat"].iloc[0]), float(res["lb_pvalue"].iloc[0])


def evaluate_rolling_window(
    df: pd.DataFrame,
    eval_months: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Bloque 4: Competencia DFM-1F vs DFM-2F, VAR, SARIMAX, DM y Ljung-Box (24m)."""
    complete_df = df[list(dict.fromkeys([*DFM_COLS, *VAR_COLS]))].dropna().copy()
    target_dates = complete_df.index[-eval_months:]
    horizons = (1, 3)

    preds: dict[tuple[str, str, int], list[float]] = {}
    actuals: dict[str, list[float]] = {
        col: complete_df.loc[target_dates, col].to_numpy(dtype=float).tolist() for col in VAR_COLS
    }

    def record_pred(var_name: str, model_name: str, h: int, value: float) -> None:
        preds.setdefault((var_name, model_name, h), []).append(value)

    # Nowcast realista h=0 con ragged-edge contemporáneo para DFM-1F y DFM-2F
    for target_date in target_dates:
        window_df = complete_df.loc[:target_date]
        for n_fac, label in ((1, "Nowcast DFM-1F (h=0)"), (2, "Nowcast DFM-2F (h=0)")):
            record_pred("pbi_var12m", label, 0, _dfm_nowcast_h0(window_df, target_date, n_fac))

    for h in horizons:
        for target_date in target_dates:
            origin_date = target_date - pd.DateOffset(months=h)
            train_df = complete_df.loc[:origin_date]

            # 1) VAR para las 5 variables macro
            var_train = train_df[VAR_COLS]
            var_sel = VAR(var_train).select_order(maxlags=6)
            var_lag = max(1, int(var_sel.bic))
            var_res = VAR(var_train).fit(var_lag)
            var_fc = var_res.forecast(var_train.values[-var_res.k_ar :], steps=h)[h - 1]
            for idx, col in enumerate(VAR_COLS):
                record_pred(col, "VAR", h, float(var_fc[idx]))

            # 2) DFM-1F y DFM-2F para PBI
            for n_fac, label in ((1, "DFM-1F"), (2, "DFM-2F")):
                record_pred("pbi_var12m", label, h, _dfm_forecast_h(train_df, h, n_fac))

            # 3) SARIMAX para IPC
            sarimax_pred = _sarimax_forecast_h(train_df, h)
            record_pred("ipc_var12m", "SARIMAX", h, sarimax_pred)

            # 4) Benchmarks AR(1) y Random Walk para cada variable del sistema
            for col in VAR_COLS:
                y_hist = train_df[col]
                ar1_pred = _ar1_forecast_h(y_hist, h)
                rw_pred = float(y_hist.iloc[-1])
                record_pred(col, "AR(1)", h, ar1_pred)
                record_pred(col, "Random Walk", h, rw_pred)

    # Selección automática del DFM ganador para PBI según menor RMSE en nowcasting (h=0)
    # y desempate por h=1
    y_pbi = np.asarray(actuals["pbi_var12m"], dtype=float)
    rmse_1f_h0 = float(np.sqrt(np.mean((y_pbi - np.asarray(preds[("pbi_var12m", "Nowcast DFM-1F (h=0)", 0)])) ** 2)))
    rmse_2f_h0 = float(np.sqrt(np.mean((y_pbi - np.asarray(preds[("pbi_var12m", "Nowcast DFM-2F (h=0)", 0)])) ** 2)))
    rmse_1f_h1 = float(np.sqrt(np.mean((y_pbi - np.asarray(preds[("pbi_var12m", "DFM-1F", 1)])) ** 2)))
    rmse_2f_h1 = float(np.sqrt(np.mean((y_pbi - np.asarray(preds[("pbi_var12m", "DFM-2F", 1)])) ** 2)))

    if (rmse_2f_h0, rmse_2f_h1) < (rmse_1f_h0, rmse_1f_h1):
        winner_n_factors = 2
        winner_dfm_label = "DFM-2F"
    else:
        winner_n_factors = 1
        winner_dfm_label = "DFM-1F"

    # 5) Forecast Combination: promedio simple usando el DFM ganador + VAR en PBI, y SARIMAX + VAR en IPC
    for h in horizons:
        pbi_comb = 0.5 * (
            np.asarray(preds[("pbi_var12m", winner_dfm_label, h)])
            + np.asarray(preds[("pbi_var12m", "VAR", h)])
        )
        ipc_comb = 0.5 * (
            np.asarray(preds[("ipc_var12m", "SARIMAX", h)])
            + np.asarray(preds[("ipc_var12m", "VAR", h)])
        )
        preds[("pbi_var12m", "Forecast Combination", h)] = pbi_comb.tolist()
        preds[("ipc_var12m", "Forecast Combination", h)] = ipc_comb.tolist()

    # Construir tabla de predicciones h=1 y nowcasts h=0 (24 meses x 5 variables)
    backtest_rows: list[dict[str, object]] = []
    for var_name in VAR_COLS:
        y_real = actuals[var_name]
        dfm_1f_h0_col = preds.get((var_name, "Nowcast DFM-1F (h=0)", 0), [np.nan] * eval_months)
        dfm_2f_h0_col = preds.get((var_name, "Nowcast DFM-2F (h=0)", 0), [np.nan] * eval_months)
        dfm_1f_col = preds.get((var_name, "DFM-1F", 1), [np.nan] * eval_months)
        dfm_2f_col = preds.get((var_name, "DFM-2F", 1), [np.nan] * eval_months)
        var_col = preds[(var_name, "VAR", 1)]
        sarimax_col = preds.get((var_name, "SARIMAX", 1), [np.nan] * eval_months)
        ar1_col = preds[(var_name, "AR(1)", 1)]
        rw_col = preds[(var_name, "Random Walk", 1)]
        comb_col = preds.get((var_name, "Forecast Combination", 1), [np.nan] * eval_months)

        for idx, dt in enumerate(target_dates):
            backtest_rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "variable": var_name,
                    "actual": float(y_real[idx]),
                    "dfm_1f_nowcast_h0": (
                        float(dfm_1f_h0_col[idx]) if not np.isnan(dfm_1f_h0_col[idx]) else np.nan
                    ),
                    "dfm_2f_nowcast_h0": (
                        float(dfm_2f_h0_col[idx]) if not np.isnan(dfm_2f_h0_col[idx]) else np.nan
                    ),
                    "dfm_1f_h1": (
                        float(dfm_1f_col[idx]) if not np.isnan(dfm_1f_col[idx]) else np.nan
                    ),
                    "dfm_2f_h1": (
                        float(dfm_2f_col[idx]) if not np.isnan(dfm_2f_col[idx]) else np.nan
                    ),
                    "var_h1": float(var_col[idx]),
                    "sarimax_h1": (
                        float(sarimax_col[idx]) if not np.isnan(sarimax_col[idx]) else np.nan
                    ),
                    "ar1_h1": float(ar1_col[idx]),
                    "rw_h1": float(rw_col[idx]),
                    "forecast_combination_h1": (
                        float(comb_col[idx]) if not np.isnan(comb_col[idx]) else np.nan
                    ),
                }
            )
    backtest_df = pd.DataFrame(backtest_rows)

    # Calcular errores y métricas por (variable, modelo, horizonte)
    errors_lookup: dict[tuple[str, str, int], np.ndarray] = {}
    rmse_lookup: dict[tuple[str, str, int], float] = {}
    for (var_name, model_name, h), pred_list in preds.items():
        err = np.asarray(actuals[var_name], dtype=float) - np.asarray(pred_list, dtype=float)
        errors_lookup[(var_name, model_name, h)] = err
        rmse_lookup[(var_name, model_name, h)] = float(np.sqrt(np.mean(err**2)))

    eval_pairs: list[tuple[str, str]] = [
        ("pbi_var12m", "Nowcast DFM-1F (h=0)"),
        ("pbi_var12m", "Nowcast DFM-2F (h=0)"),
        ("pbi_var12m", "DFM-1F"),
        ("pbi_var12m", "DFM-2F"),
        ("pbi_var12m", "VAR"),
        ("pbi_var12m", "Forecast Combination"),
        ("pbi_var12m", "AR(1)"),
        ("pbi_var12m", "Random Walk"),
        ("ipc_var12m", "SARIMAX"),
        ("ipc_var12m", "VAR"),
        ("ipc_var12m", "Forecast Combination"),
        ("ipc_var12m", "AR(1)"),
        ("ipc_var12m", "Random Walk"),
        ("cobre_var12m", "VAR"),
        ("cobre_var12m", "AR(1)"),
        ("cobre_var12m", "Random Walk"),
        ("tipo_cambio_var12m", "VAR"),
        ("tipo_cambio_var12m", "AR(1)"),
        ("tipo_cambio_var12m", "Random Walk"),
        ("tasa_ref", "VAR"),
        ("tasa_ref", "AR(1)"),
        ("tasa_ref", "Random Walk"),
    ]

    rows: list[dict[str, object]] = []
    for var_name, model_name in eval_pairs:
        ar1_h1 = rmse_lookup[(var_name, "AR(1)", 1)]
        ar1_h3 = rmse_lookup[(var_name, "AR(1)", 3)]
        rw_h1 = rmse_lookup[(var_name, "Random Walk", 1)]
        rw_h3 = rmse_lookup[(var_name, "Random Walk", 3)]

        if model_name in ("Nowcast DFM-1F (h=0)", "Nowcast DFM-2F (h=0)"):
            rmse_h0 = rmse_lookup[(var_name, model_name, 0)]
            err_h0 = errors_lookup[(var_name, model_name, 0)]
            lb_stat_h1, lb_pval_h1 = ljung_box_test(err_h0, lags=6)
            dm_stat_h1, dm_pval_h1 = diebold_mariano_test(
                err_h0, errors_lookup[(var_name, "Random Walk", 1)], horizon=1
            )
            rows.append(
                {
                    "variable": var_name,
                    "model": model_name,
                    "rmse_h0": round(rmse_h0, 4),
                    "rmse_h1": np.nan,
                    "rmse_h3": np.nan,
                    "rel_ar1_h1": round(rmse_h0 / ar1_h1, 3),
                    "rel_rw_h1": round(rmse_h0 / rw_h1, 3),
                    "rel_ar1_h3": np.nan,
                    "rel_rw_h3": np.nan,
                    "dm_stat_h1": round(dm_stat_h1, 3),
                    "dm_pval_h1": round(dm_pval_h1, 4),
                    "dm_stat_h3": np.nan,
                    "dm_pval_h3": np.nan,
                    "lb_stat_h1": round(lb_stat_h1, 3),
                    "lb_pval_h1": round(lb_pval_h1, 4),
                    "n_eval": eval_months,
                }
            )
            continue

        rmse_h1 = rmse_lookup[(var_name, model_name, 1)]
        rmse_h3 = rmse_lookup[(var_name, model_name, 3)]
        err_h1 = errors_lookup[(var_name, model_name, 1)]
        err_h3 = errors_lookup[(var_name, model_name, 3)]
        lb_stat_h1, lb_pval_h1 = ljung_box_test(err_h1, lags=6)

        if model_name == "Random Walk":
            dm_stat_h1, dm_pval_h1 = np.nan, np.nan
            dm_stat_h3, dm_pval_h3 = np.nan, np.nan
        else:
            dm_stat_h1, dm_pval_h1 = diebold_mariano_test(
                err_h1, errors_lookup[(var_name, "Random Walk", 1)], horizon=1
            )
            dm_stat_h3, dm_pval_h3 = diebold_mariano_test(
                err_h3, errors_lookup[(var_name, "Random Walk", 3)], horizon=3
            )

        rows.append(
            {
                "variable": var_name,
                "model": model_name,
                "rmse_h0": np.nan,
                "rmse_h1": round(rmse_h1, 4),
                "rmse_h3": round(rmse_h3, 4),
                "rel_ar1_h1": round(rmse_h1 / ar1_h1, 3),
                "rel_rw_h1": round(rmse_h1 / rw_h1, 3),
                "rel_ar1_h3": round(rmse_h3 / ar1_h3, 3),
                "rel_rw_h3": round(rmse_h3 / rw_h3, 3),
                "dm_stat_h1": round(dm_stat_h1, 3) if not np.isnan(dm_stat_h1) else np.nan,
                "dm_pval_h1": round(dm_pval_h1, 4) if not np.isnan(dm_pval_h1) else np.nan,
                "dm_stat_h3": round(dm_stat_h3, 3) if not np.isnan(dm_stat_h3) else np.nan,
                "dm_pval_h3": round(dm_pval_h3, 4) if not np.isnan(dm_pval_h3) else np.nan,
                "lb_stat_h1": round(lb_stat_h1, 3),
                "lb_pval_h1": round(lb_pval_h1, 4),
                "n_eval": eval_months,
            }
        )

    return pd.DataFrame(rows), backtest_df, winner_n_factors


def main() -> int:
    """Ejecuta los 4 bloques econométricos y guarda todas las salidas en output/."""
    if not PROCESSED_INPUT_PATH.exists():
        print(f"[ERROR] No existe el archivo procesado: {PROCESSED_INPUT_PATH}", file=sys.stderr)
        return 1

    df = pd.read_csv(PROCESSED_INPUT_PATH, parse_dates=["date"], index_col="date").sort_index()
    df.index.freq = "MS"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Bloque 2: VAR estructural + VAR auxiliar oportuno (4 series hasta último dato real) + IRF
    var_fc_df, irf_df, var_res = fit_var_and_irf(df)
    timely_fc_df, timely_var_res = fit_timely_var_forecast(df)
    var_fc_path = OUTPUT_DIR / "var_forecast.csv"
    timely_fc_path = OUTPUT_DIR / "var_timely_forecast.csv"
    irf_path = OUTPUT_DIR / "irf_results.csv"
    var_fc_df.to_csv(var_fc_path, index=False)
    timely_fc_df.to_csv(timely_fc_path, index=False)
    irf_df.to_csv(irf_path, index=False)

    # Bloque 3: SARIMAX Inflación
    sarimax_df = fit_sarimax_ipc(df, var_res=timely_var_res)
    sarimax_path = OUTPUT_DIR / "sarimax_ipc.csv"
    sarimax_df.to_csv(sarimax_path, index=False)

    # Bloque 4: Competencia DFM-1F vs DFM-2F + Validación Rolling-Window 24 meses
    eval_df, backtest_df, winner_n_factors = evaluate_rolling_window(df, eval_months=24)
    eval_path = OUTPUT_DIR / "model_evaluation.csv"
    backtest_path = OUTPUT_DIR / "backtest_predictions.csv"
    eval_df.to_csv(eval_path, index=False)
    backtest_df.to_csv(backtest_path, index=False)

    # Bloque 1: Nowcast final del PBI usando automáticamente el DFM ganador
    nowcast_df = fit_dfm_and_nowcast(df, n_factors=winner_n_factors)
    nowcast_path = OUTPUT_DIR / "nowcast_pbi.csv"
    nowcast_df.to_csv(nowcast_path, date_format="%Y-%m-%d")

    print(f"=== BLOQUE 1: NOWCAST DEL PBI (GANADOR COMPETENCIA: DFM-{winner_n_factors}F) ===")
    print(nowcast_df.tail(5).to_string())

    print(f"\n=== BLOQUE 2: SISTEMA VAR({var_res.k_ar}) — PRONÓSTICO 6M ===")
    pbi_var_fc = var_fc_df[var_fc_df["variable"] == "pbi_var12m"]
    print("Pronóstico VAR para PBI (var% 12m):")
    print(pbi_var_fc.to_string(index=False))

    print(f"\nPronóstico VAR({timely_var_res.k_ar}) oportuno (4 variables hasta último dato real):")
    print(
        timely_fc_df[timely_fc_df["variable"].isin(["tipo_cambio_var12m", "tasa_ref"])].to_string(
            index=False
        )
    )

    print("\n=== BLOQUE 3: SARIMAX INFLACIÓN (IPC var% 12m) — PRONÓSTICO 6M ===")
    print(sarimax_df.to_string(index=False))

    print("\n=== BLOQUE 4: EVALUACIÓN OUT-OF-SAMPLE (ROLLING 24M, HASTA 2026-08-01) ===")
    print("Nota: rel_rw < 1.0 y dm_stat < 0 indican menor error que Random Walk; lb_pval_h1 > 0.05 indica ruido blanco.")
    print(eval_df.to_string(index=False))

    print("\nArchivos guardados en output/:")
    for p in (nowcast_path, var_fc_path, timely_fc_path, irf_path, sarimax_path, eval_path, backtest_path):
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
