"""Generación de gráficos ejecutivos (300 DPI) en output/figures/."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "macro_clean.csv"
OUTPUT_DIR = ROOT_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"

NAVY = "#1B365D"
CRIMSON = "#B8332A"
STEEL = "#2E6B9E"
SLATE = "#64748B"
TEAL = "#1F7A70"
GRID_COLOR = "#E5E7EB"
SPINE_COLOR = "#9CA3AF"
TARGET_GREEN = "#D1FAE5"

SOURCE_FOOTER = "Fuente: BCRP | Elaboración propia"


def apply_executive_style() -> None:
    """Configura la estética minimalista global para todos los gráficos."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E5E7EB",
            "legend.framealpha": 0.92,
        }
    )


def style_axes(ax: plt.Axes) -> None:
    """Oculta bordes superior y derecho y suaviza ejes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(colors="#374151", length=3)
    ax.set_axisbelow(True)


def _anchored_forecast(
    hist_series: pd.Series,
    fc_df: pd.DataFrame,
    anchor_date: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Une el último dato real ancla con las proyecciones estrictamente posteriores a él."""
    future_fc = fc_df[pd.to_datetime(fc_df["date"]) > anchor_date].head(6)
    anchor_val = float(hist_series.loc[anchor_date])
    fc_dates = pd.to_datetime(future_fc["date"])
    dates = pd.DatetimeIndex([anchor_date, *fc_dates])
    mean_vals = np.array([anchor_val, *future_fc["forecast"].to_numpy(dtype=float)])
    low_vals = np.array([anchor_val, *future_fc["lower_95"].to_numpy(dtype=float)])
    high_vals = np.array([anchor_val, *future_fc["upper_95"].to_numpy(dtype=float)])
    return dates, mean_vals, low_vals, high_vals


def plot_macro_dashboard(
    clean_df: pd.DataFrame,
    nowcast_df: pd.DataFrame,
    var_fc_df: pd.DataFrame,
    var_timely_df: pd.DataFrame,
    sarimax_df: pd.DataFrame,
) -> Path:
    """Figura 1: Panel 2x2 de evolución histórica reciente (desde 2022) y proyecciones."""
    hist = clean_df.loc["2022-01-01":].copy()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    fig.subplots_adjust(hspace=0.36, wspace=0.20, top=0.87, bottom=0.10, left=0.06, right=0.97)

    # --- (a) PBI interanual: Historia + DFM Nowcast + VAR ---
    ax = axes[0, 0]
    style_axes(ax)
    pbi_hist = hist["pbi_var12m"].dropna()
    ax.plot(pbi_hist.index, pbi_hist.values, color=NAVY, lw=2.0, label="Histórico BCRP")
    ax.axhline(0, color=SPINE_COLOR, lw=0.8, ls="--")

    # DFM Nowcast (sep-oct 2026) anclado al último PBI observado (ago 2026)
    pbi_anchor = pbi_hist.index[-1]
    dfm_rows = nowcast_df[nowcast_df["is_nowcast"]].copy()
    dfm_dates = pd.DatetimeIndex([pbi_anchor, *dfm_rows.index])
    dfm_vals = np.array([pbi_hist.iloc[-1], *dfm_rows["dfm_nowcast"].to_numpy(dtype=float)])
    dfm_lo = np.array([pbi_hist.iloc[-1], *dfm_rows["dfm_lower_95"].to_numpy(dtype=float)])
    dfm_hi = np.array([pbi_hist.iloc[-1], *dfm_rows["dfm_upper_95"].to_numpy(dtype=float)])

    selected_dfm = (
        str(nowcast_df["selected_model"].iloc[0])
        if "selected_model" in nowcast_df.columns
        else "DFM-1F"
    )
    dfm_range_label = (
        f"{dfm_rows.index.min().strftime('%b')}–{dfm_rows.index.max().strftime('%b %Y')}"
        if len(dfm_rows) > 1
        else dfm_rows.index[0].strftime("%b %Y")
    )

    ax.fill_between(
        dfm_dates, dfm_lo, dfm_hi, color=CRIMSON, alpha=0.14, label=f"IC 95% {selected_dfm}"
    )
    ax.plot(
        dfm_dates,
        dfm_vals,
        color=CRIMSON,
        lw=2.0,
        ls="-",
        marker="o",
        markersize=5,
        markevery=slice(1, None),
        label=f"Nowcast {selected_dfm} ({dfm_range_label})",
        zorder=4,
    )
    for idx, (dt, val) in enumerate(zip(dfm_rows.index, dfm_rows["dfm_nowcast"])):
        offset = (-28, 10) if idx == 0 else (16, -12)
        ax.annotate(
            f"{val:.1f}%",
            xy=(dt, val),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color=CRIMSON,
        )

    # VAR(2) forecast para PBI
    var_pbi = var_fc_df[var_fc_df["variable"] == "pbi_var12m"]
    v_dates, v_mean, v_lo, v_hi = _anchored_forecast(pbi_hist, var_pbi, pbi_anchor)
    ax.fill_between(v_dates, v_lo, v_hi, color=STEEL, alpha=0.12)
    ax.plot(v_dates, v_mean, color=STEEL, lw=1.8, ls="--", label="Pronóstico VAR(2)")

    ax.set_title("(a) PBI Mensual (var. % interanual)", loc="left", pad=8)
    ax.set_ylabel("%")
    ax.set_ylim(-3, 12)
    ax.legend(loc="upper left", ncol=2)

    # --- (b) Inflación IPC: Historia + SARIMAX ---
    ax = axes[0, 1]
    style_axes(ax)
    ipc_hist = hist["ipc_var12m"].dropna()
    ax.axhspan(1.0, 3.0, color=TARGET_GREEN, alpha=0.45, label="Rango meta BCRP (1%–3%)")
    ax.plot(ipc_hist.index, ipc_hist.values, color=NAVY, lw=2.0, label="Histórico IPC")

    s_dates, s_mean, s_lo, s_hi = _anchored_forecast(ipc_hist, sarimax_df, ipc_hist.index[-1])
    ax.fill_between(s_dates, s_lo, s_hi, color=CRIMSON, alpha=0.16, label="IC 95% SARIMAX")
    ax.plot(s_dates, s_mean, color=CRIMSON, lw=2.0, ls="--", label="Pronóstico SARIMAX")

    ax.set_title("(b) Inflación Lima Metropolitana (var. % interanual)", loc="left", pad=8)
    ax.set_ylabel("%")
    ax.legend(loc="upper right", ncol=1)

    # --- (c) Tipo de Cambio interanual: Historia + VAR oportuno (desde oct 2026) ---
    ax = axes[1, 0]
    style_axes(ax)
    tc_hist = hist["tipo_cambio_var12m"].dropna()
    ax.axhline(0, color=SPINE_COLOR, lw=0.8, ls="--")
    ax.plot(tc_hist.index, tc_hist.values, color=NAVY, lw=2.0, label="Histórico Tipo de Cambio")

    var_tc = var_timely_df[var_timely_df["variable"] == "tipo_cambio_var12m"]
    tc_anchor = tc_hist.index[-1]
    tc_dates, tc_mean, tc_lo, tc_hi = _anchored_forecast(tc_hist, var_tc, tc_anchor)
    ax.fill_between(tc_dates, tc_lo, tc_hi, color=STEEL, alpha=0.16, label="IC 95% VAR(2)")
    ax.plot(tc_dates, tc_mean, color=STEEL, lw=2.0, ls="--", label="Pronóstico VAR(2)")

    ax.set_title("(c) Tipo de Cambio Interbancario (var. % interanual)", loc="left", pad=8)
    ax.set_ylabel("%")
    ax.legend(loc="upper right")

    # --- (d) Tasa de Referencia: Historia + VAR oportuno (desde oct 2026) ---
    ax = axes[1, 1]
    style_axes(ax)
    rate_hist = hist["tasa_ref"].dropna()
    ax.plot(rate_hist.index, rate_hist.values, color=NAVY, lw=2.0, label="Tasa de Referencia BCRP")

    var_rate = var_timely_df[var_timely_df["variable"] == "tasa_ref"]
    r_anchor = rate_hist.index[-1]
    r_dates, r_mean, r_lo, r_hi = _anchored_forecast(rate_hist, var_rate, r_anchor)
    ax.fill_between(r_dates, r_lo, r_hi, color=STEEL, alpha=0.16, label="IC 95% VAR(2)")
    ax.plot(r_dates, r_mean, color=STEEL, lw=2.0, ls="--", label="Pronóstico VAR(2)")

    ax.set_title("(d) Tasa de Referencia de Política Monetaria (%)", loc="left", pad=8)
    ax.set_ylabel("%")
    ax.legend(loc="lower right")

    # Formato común del eje de fechas
    for row in axes:
        for axis in row:
            axis.xaxis.set_major_locator(mdates.YearLocator())
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    last_obs_str = hist.index.max().strftime("%b %Y")
    fig.suptitle(
        "Monitor Macroeconómico del Perú: Evolución Reciente, Nowcast y Proyecciones",
        fontsize=14,
        fontweight="bold",
        color="#111827",
        y=0.96,
    )
    fig.text(
        0.5,
        0.915,
        f"Muestra histórica reciente (ene 2022 – {last_obs_str}) | Proyecciones a 6 meses con intervalos al 95%",
        ha="center",
        fontsize=10,
        color="#4B5563",
    )
    fig.text(0.06, 0.025, SOURCE_FOOTER, ha="left", fontsize=8.5, color="#6B7280")

    out_path = FIGURES_DIR / "01_macro_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_irf_shocks(irf_df: pd.DataFrame) -> Path:
    """Figura 2: Panel 2x4 con IRF ortogonalizadas ante shocks de Tasa y Cobre."""
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.8), dpi=300, sharex=True)
    fig.subplots_adjust(hspace=0.46, wspace=0.24, top=0.82, bottom=0.11, left=0.06, right=0.98)

    shocks = [
        ("tasa_ref", "Shock Política Monetaria (+1 D.E. Tasa Ref.)", CRIMSON),
        ("cobre_var12m", "Shock Externo (+1 D.E. Precio del Cobre)", TEAL),
    ]
    responses = [
        ("pbi_var12m", "PBI (var. % 12m)"),
        ("ipc_var12m", "Inflación IPC (var. % 12m)"),
        ("tipo_cambio_var12m", "Tipo de Cambio (var. % 12m)"),
        ("tasa_ref", "Tasa de Referencia (p.p.)"),
    ]

    for row_idx, (impulse_col, row_label, color) in enumerate(shocks):
        for col_idx, (resp_col, resp_title) in enumerate(responses):
            ax = axes[row_idx, col_idx]
            style_axes(ax)
            sub = irf_df[(irf_df["impulse"] == impulse_col) & (irf_df["response"] == resp_col)]

            ax.axhline(0, color="#4B5563", lw=0.9, ls="--")
            ax.fill_between(
                sub["horizon"],
                sub["lower_95"],
                sub["upper_95"],
                color=color,
                alpha=0.16,
            )
            ax.plot(sub["horizon"], sub["irf"], color=color, lw=2.0)

            ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
            if row_idx == 0:
                ax.set_title(resp_title, pad=8)
            if row_idx == 1:
                ax.set_xlabel("Horizonte (meses)")
            if col_idx == 0:
                ax.set_ylabel("Respuesta (p.p.)")

        # Etiqueta descriptiva por fila
        axes[row_idx, 0].text(
            0.0,
            1.18 if row_idx == 0 else 1.13,
            row_label,
            transform=axes[row_idx, 0].transAxes,
            fontsize=10,
            fontweight="bold",
            color=color,
        )

    fig.suptitle(
        "Funciones Impulso-Respuesta Ortogonalizadas (VAR(2), Descomposición de Cholesky)",
        fontsize=13.5,
        fontweight="bold",
        color="#111827",
        y=0.96,
    )
    fig.text(
        0.5,
        0.915,
        "Orden causal: Cobre → PBI → IPC → Tipo de Cambio → Tasa de Referencia | Bandas Monte Carlo al 95% (500 réplicas)",
        ha="center",
        fontsize=9.8,
        color="#4B5563",
    )
    fig.text(0.06, 0.025, SOURCE_FOOTER, ha="left", fontsize=8.5, color="#6B7280")

    out_path = FIGURES_DIR / "02_irf_shocks.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_rmse_benchmark(eval_df: pd.DataFrame) -> Path:
    """Figura 3: Barras agrupadas de RMSE relativo al Random Walk para h=1 y h=3."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.0), dpi=300, sharey=True)
    fig.subplots_adjust(wspace=0.09, top=0.76, bottom=0.15, left=0.06, right=0.98)

    var_labels = {
        "pbi_var12m": "PBI",
        "ipc_var12m": "Inflación IPC",
        "cobre_var12m": "Cobre",
        "tipo_cambio_var12m": "Tipo de Cambio",
        "tasa_ref": "Tasa Ref.",
    }
    var_order = ["pbi_var12m", "ipc_var12m", "cobre_var12m", "tipo_cambio_var12m", "tasa_ref"]
    model_specs = [
        ("DFM-1F", CRIMSON),
        ("DFM-2F", "#D97706"),
        ("SARIMAX", TEAL),
        ("VAR", STEEL),
        ("AR(1)", SLATE),
    ]

    x_base = np.arange(len(var_order), dtype=float)
    bar_width = 0.19

    for panel_idx, (metric_col, horizon_title) in enumerate(
        [("rel_rw_h1", "Horizonte h = 1 mes"), ("rel_rw_h3", "Horizonte h = 3 meses")]
    ):
        ax = axes[panel_idx]
        style_axes(ax)
        ax.axhspan(0, 1.0, color=TARGET_GREEN, alpha=0.25, zorder=0)
        ax.axhline(1.0, color="#111827", lw=1.2, ls="--", label="Random Walk (= 1.00)")

        for var_idx, var_name in enumerate(var_order):
            sub_var = eval_df[(eval_df["variable"] == var_name) & (eval_df["model"] != "Random Walk")]
            present_models = [
                (m, c) for m, c in model_specs if m in sub_var["model"].values
            ]
            n_models = len(present_models)
            offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_width

            for offset, (m_name, m_color) in zip(offsets, present_models):
                val = float(sub_var.loc[sub_var["model"] == m_name, metric_col].iloc[0])
                bar = ax.bar(
                    x_base[var_idx] + offset,
                    val,
                    width=bar_width * 0.90,
                    color=m_color,
                    alpha=0.92,
                    zorder=3,
                )
                ax.annotate(
                    f"{val:.2f}",
                    xy=(bar[0].get_x() + bar[0].get_width() / 2.0, val),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold" if val < 1.0 else "normal",
                    color="#065F46" if val < 1.0 else "#374151",
                )

        ax.set_xticks(x_base)
        ax.set_xticklabels([var_labels[v] for v in var_order])
        ax.set_title(horizon_title, pad=10)
        ax.set_ylim(0, 1.85)
        if panel_idx == 0:
            ax.set_ylabel("RMSE relativo (RMSE modelo / RMSE Random Walk)")

    # Leyenda unificada arriba de ambos paneles
    handles = [
        plt.Line2D([0], [0], color="#111827", lw=1.2, ls="--", label="Benchmark Random Walk (1.00)"),
        *[plt.Rectangle((0, 0), 1, 1, facecolor=c, label=m) for m, c in model_specs],
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.88),
        ncol=6,
        frameon=True,
    )

    fig.suptitle(
        "Desempeño Out-of-Sample: RMSE Relativo al Random Walk (Rolling-Window 24 Meses)",
        fontsize=13.5,
        fontweight="bold",
        color="#111827",
        y=0.97,
    )
    fig.text(
        0.5,
        0.92,
        "Valores < 1.00 (zona sombreada) indican mayor precisión predictiva que el Random Walk (evaluación hasta ago 2026)",
        ha="center",
        fontsize=9.5,
        color="#4B5563",
    )
    fig.text(0.07, 0.03, SOURCE_FOOTER, ha="left", fontsize=8.5, color="#6B7280")

    out_path = FIGURES_DIR / "03_rmse_benchmark.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_backtest_comparison(
    backtest_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    selected_dfm: str = "DFM-1F",
) -> Path:
    """Figura 4: Panel 1x2 comparando real observado vs pronósticos h=1 en los últimos 24 meses."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300)
    fig.subplots_adjust(wspace=0.18, top=0.82, bottom=0.17, left=0.06, right=0.98)

    dfm_prefix = "dfm_2f" if selected_dfm == "DFM-2F" else "dfm_1f"
    panel_specs = [
        (
            "pbi_var12m",
            "(a) PBI Mensual: Backtest h = 1 (24 meses)",
            f"{dfm_prefix}_h1",
            selected_dfm,
            CRIMSON,
            f"Combination ({selected_dfm} + VAR)",
        ),
        (
            "ipc_var12m",
            "(b) Inflación IPC: Backtest h = 1 (24 meses)",
            "sarimax_h1",
            "SARIMAX",
            TEAL,
            "Combination (SARIMAX + VAR)",
        ),
    ]

    def get_rmse(var_name: str, model_name: str, col: str = "rmse_h1") -> float:
        row = eval_df[(eval_df["variable"] == var_name) & (eval_df["model"] == model_name)]
        return float(row[col].iloc[0])

    for ax, (var_name, title, best_col, best_label, best_color, comb_label) in zip(
        axes, panel_specs
    ):
        style_axes(ax)
        sub = backtest_df[backtest_df["variable"] == var_name].copy()
        dates = pd.to_datetime(sub["date"])

        rmse_best = get_rmse(var_name, best_label)
        rmse_ar1 = get_rmse(var_name, "AR(1)")
        rmse_comb = get_rmse(var_name, "Forecast Combination")

        ax.plot(
            dates,
            sub["actual"],
            color="#111827",
            lw=2.3,
            marker="o",
            markersize=3.2,
            label="Real observado (BCRP)",
            zorder=6,
        )
        h0_col = f"{dfm_prefix}_nowcast_h0"
        h0_model_label = f"Nowcast {selected_dfm} (h=0)"
        if var_name == "pbi_var12m" and h0_col in sub.columns:
            rmse_h0 = get_rmse(var_name, h0_model_label, col="rmse_h0")
            ax.plot(
                dates,
                sub[h0_col],
                color=TEAL,
                lw=2.0,
                ls="-",
                marker="s",
                markersize=2.8,
                label=f"Nowcast {selected_dfm} h=0 (RMSE={rmse_h0:.2f})",
                zorder=5,
            )
        ax.plot(
            dates,
            sub[best_col],
            color=best_color,
            lw=1.7,
            ls="--",
            label=f"{best_label} h=1 (RMSE={rmse_best:.2f})",
            zorder=4,
        )
        ax.plot(
            dates,
            sub["forecast_combination_h1"],
            color=STEEL,
            lw=1.7,
            ls="-.",
            label=f"{comb_label} (RMSE={rmse_comb:.2f})",
            zorder=3,
        )
        ax.plot(
            dates,
            sub["ar1_h1"],
            color=SLATE,
            lw=1.5,
            ls=":",
            label=f"AR(1) Benchmark (RMSE={rmse_ar1:.2f})",
            zorder=2,
        )

        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel("Var. % interanual")
        if var_name == "pbi_var12m":
            ax.set_ylim(-0.3, 8.4)
            ax.legend(loc="upper right", fontsize=7.5)
        else:
            ax.legend(loc="upper left", fontsize=7.8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    fig.suptitle(
        "Auditoría Out-of-Sample (h = 1 mes): Dato Real vs. Trayectorias Pronosticadas",
        fontsize=13.5,
        fontweight="bold",
        color="#111827",
        y=0.96,
    )
    fig.text(
        0.5,
        0.91,
        "Evaluación recursiva rolling-window (sep 2024 – ago 2026) | Sin data leakage en estandarización ni parámetros",
        ha="center",
        fontsize=9.5,
        color="#4B5563",
    )
    fig.text(0.06, 0.03, SOURCE_FOOTER, ha="left", fontsize=8.5, color="#6B7280")

    out_path = FIGURES_DIR / "04_backtest_real_vs_forecast.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> int:
    """Carga los resultados modelados y genera las 4 figuras ejecutivas."""
    required = {
        "clean": PROCESSED_PATH,
        "nowcast": OUTPUT_DIR / "nowcast_pbi.csv",
        "var_fc": OUTPUT_DIR / "var_forecast.csv",
        "var_timely": OUTPUT_DIR / "var_timely_forecast.csv",
        "irf": OUTPUT_DIR / "irf_results.csv",
        "sarimax": OUTPUT_DIR / "sarimax_ipc.csv",
        "eval": OUTPUT_DIR / "model_evaluation.csv",
        "backtest": OUTPUT_DIR / "backtest_predictions.csv",
    }
    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        print(f"[ERROR] Faltan archivos requeridos: {', '.join(missing)}", file=sys.stderr)
        return 1

    apply_executive_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_csv(required["clean"], parse_dates=["date"], index_col="date").sort_index()
    nowcast_df = pd.read_csv(required["nowcast"], parse_dates=["date"], index_col="date").sort_index()
    var_fc_df = pd.read_csv(required["var_fc"])
    var_timely_df = pd.read_csv(required["var_timely"])
    irf_df = pd.read_csv(required["irf"])
    sarimax_df = pd.read_csv(required["sarimax"])
    eval_df = pd.read_csv(required["eval"])
    backtest_df = pd.read_csv(required["backtest"])

    selected_dfm = (
        str(nowcast_df["selected_model"].iloc[0])
        if "selected_model" in nowcast_df.columns
        else "DFM-1F"
    )
    fig1 = plot_macro_dashboard(clean_df, nowcast_df, var_fc_df, var_timely_df, sarimax_df)
    fig2 = plot_irf_shocks(irf_df)
    fig3 = plot_rmse_benchmark(eval_df)
    fig4 = plot_backtest_comparison(backtest_df, eval_df, selected_dfm=selected_dfm)

    print("Figuras generadas en 300 DPI:")
    for path in (fig1, fig2, fig3, fig4):
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
