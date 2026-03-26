# -*- coding: utf-8 -*-
"""
Paso 2 — VAR básico con IRF y FEVD
- Selección de rezagos (AIC/BIC/HQIC)
- Estimación VAR
- Export IRF y FEVD (con detección robusta del eje de horizonte)
- Diagnósticos básicos y figura de IRFs
+ (NUEVO) Export de gráficos adicionales para tesis (roots, IRFs clave, acumulado, ACF residuos)
"""
from pathlib import Path
import warnings
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

def plot_roots_unit_circle(var_fit, out_png):
    """
    Grafica las raíces inversas del VAR en el plano complejo y el círculo unitario.
    Así, un VAR estable aparece con puntos dentro del círculo (|1/z| < 1).
    Nota: el criterio de estabilidad en `statsmodels` sigue siendo |z| > 1
    sobre las raíces originales.
    """
    roots = np.asarray(var_fit.roots, dtype=complex)
    inv_roots = 1.0 / roots
    fig, ax = plt.subplots(figsize=(6, 6))
    # círculo unitario
    theta = np.linspace(0, 2*np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), linewidth=1.0)
    # raíces inversas (estabilidad visual "adentro del círculo")
    ax.scatter(np.real(inv_roots), np.imag(inv_roots), s=35)
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_aspect("equal", "box")
    ax.set_title("Raíces inversas del VAR y círculo unitario (estable si puntos quedan dentro)")
    ax.set_xlabel("Parte real")
    ax.set_ylabel("Parte imaginaria")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

def _get_orth_irfs(var_fit, H):
    irf_obj = var_fit.irf(H)
    orth = getattr(irf_obj, "orth_irfs", None)
    if orth is None:
        orth = irf_obj.irfs
    return orth

def plot_irf_single(var_fit, vars_order, H, shock_name, response_name, out_png):
    """
    Exporta una IRF ortogonalizada (Cholesky) para un par (shock -> respuesta).
    shock_name y response_name deben coincidir con vars_order (minúscula).
    """
    orth = _get_orth_irfs(var_fit, H)
    t = np.arange(orth.shape[0])

    j = vars_order.index(shock_name)
    i = vars_order.index(response_name)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(t, orth[:, i, j])
    ax.axhline(0, linewidth=0.8)
    ax.set_xlabel("h (meses)")
    ax.set_ylabel("Respuesta (pp, aprox.)")
    ax.set_title(f"IRF (Cholesky) — shock: {shock_name} → respuesta: {response_name}")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

def plot_irf_cumulative(var_fit, vars_order, H, shock_name, response_name, out_png):
    """
    Exporta la IRF acumulada (suma) para el par (shock -> respuesta).
    Útil para un pass-through acumulado aproximado en horizonte H.
    """
    orth = _get_orth_irfs(var_fit, H)
    t = np.arange(orth.shape[0])

    j = vars_order.index(shock_name)
    i = vars_order.index(response_name)

    cum = np.cumsum(orth[:, i, j])

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(t, cum)
    ax.axhline(0, linewidth=0.8)
    ax.set_xlabel("h (meses)")
    ax.set_ylabel("Acumulado (pp)")
    ax.set_title(f"IRF acumulada — shock: {shock_name} → respuesta: {response_name}")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

def plot_resid_acf_grid(resid_df, out_png, nlags=24):
    """
    Exporta una grilla simple de ACF de residuos (una por variable).
    Diagnóstico rápido de autocorrelación remanente.
    """
    cols = list(resid_df.columns)
    k = len(cols)
    fig, axes = plt.subplots(k, 1, figsize=(7.2, 2.2*k), squeeze=False)
    for idx, col in enumerate(cols):
        ax = axes[idx, 0]
        plot_acf(resid_df[col].dropna(), lags=min(nlags, len(resid_df)//2), ax=ax, zero=False)
        ax.set_title(f"ACF residuos — {col}")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

# ---- Cargar config (00_config.py en la misma carpeta) ----
import importlib.util
_spec = importlib.util.spec_from_file_location("cfg", str(Path(__file__).with_name("00_config.py")))
cfg = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cfg)


# --------------------------
# Utilidades
# --------------------------
def select_lags(df: pd.DataFrame, pmax: int, crit: str) -> int:
    """Elige rezagos con criterio (AIC/BIC/HQIC). Fallback razonable si no hay valor."""
    sel = VAR(df).select_order(maxlags=pmax)
    chosen = sel.selected_orders.get(crit.lower(), None)
    if chosen is None or int(chosen) < 1:
        chosen = 2 if pmax >= 2 else 1
    print(f"[INFO] Lags por {crit.upper()}: p={chosen} (aic={sel.aic}, bic={sel.bic}, hqic={sel.hqic})")
    return int(chosen)


def export_irf_fevd(var_fit, vars_order, H: int, out_rob: Path):
    """
    Exporta:
      - IRF (baseline): out/robustness/irf_baseline.(parquet|csv)
      - FEVD (baseline, normalizada por shocks): out/robustness/fevd_baseline.(parquet|csv)
    Devuelve: (irf_path, fevd_path)
    """
    out_rob.mkdir(parents=True, exist_ok=True)

    # === IRF ===
    irf_obj = var_fit.irf(H)
    orth = getattr(irf_obj, "orth_irfs", None)
    if orth is None:
        orth = irf_obj.irfs  # shape: (H+1, k, k)  [h, variable, shock]

    recs_irf = []
    for h in range(orth.shape[0]):
        for i, var in enumerate(vars_order):
            for j, shock in enumerate(vars_order):
                recs_irf.append({
                    "h": int(h),
                    "variable": var,
                    "shock": shock,
                    "value": float(orth[h, i, j])
                })
    irf_df = pd.DataFrame(recs_irf)

    irf_parquet = out_rob / "irf_baseline.parquet"
    try:
        irf_df.to_parquet(irf_parquet, index=False)
        irf_path = irf_parquet
    except Exception:
        irf_csv = irf_parquet.with_suffix(".csv")
        irf_df.to_csv(irf_csv, index=False)
        print(f"[WARN] Sin engine parquet; guardé CSV en: {irf_csv}")
        irf_path = irf_csv

    # === FEVD: detectar el eje de horizonte usando H+1 y validar normalización ===
    fevd_obj = var_fit.fevd(H)

    decomp = getattr(fevd_obj, "decomp", None)
    if decomp is None:
        decomp = getattr(fevd_obj, "decomp_", None)
    if decomp is None:
        raise RuntimeError("FEVD no expone 'decomp' ni 'decomp_' en esta versión de statsmodels.")

    A = np.asarray(decomp, dtype=float)  # 3D
    k = len(vars_order)
    H1 = H + 1  # esperamos h = 0..H

    # 1) Identificar el eje cuyo tamaño == H+1 (ése debe ser el horizonte)
    h_axis = None
    for ax in range(A.ndim):
        if A.shape[ax] == H1:
            h_axis = ax
            break

    # 2) Si no aparece, elegimos un eje cuyo tamaño != k y validamos
    if h_axis is None:
        cand = [ax for ax in range(A.ndim) if A.shape[ax] != k]
        if cand:
            h_axis = cand[0]
        else:
            raise RuntimeError(f"No pude identificar eje de horizonte en FEVD. shape={A.shape}, k={k}, H+1={H1}")

    # 3) Getter uniforme get(h,i,j) y cantidad de steps
    def make_getter(A, h_axis):
        if h_axis == 0:           # (h, i, j)
            def get(h, i, j): return float(A[h, i, j])
            steps = A.shape[0]
        elif h_axis == 1:         # (i, h, j)
            def get(h, i, j): return float(A[i, h, j])
            steps = A.shape[1]
        elif h_axis == 2:         # (i, j, h)
            def get(h, i, j): return float(A[i, j, h])
            steps = A.shape[2]
        else:
            raise RuntimeError("A tiene más de 3 ejes, inesperado para FEVD.")
        return get, steps

    get, steps = make_getter(A, h_axis)

    # 4) Validar que para un h fijo, sum_j share(i,h,j) ≈ 1 para todo i
    test_h = min(1, steps - 1)
    sums = [sum(get(test_h, i, j) for j in range(k)) for i in range(k)]
    if not np.allclose(sums, 1.0, atol=1e-6):
        # Si el eje era el 1, intentamos reinterpretar (j, h, i)
        if h_axis == 1:
            def get(h, i, j): return float(A[j, h, i])  # swap i<->j
            sums = [sum(get(test_h, i, j) for j in range(k)) for i in range(k)]
            if not np.allclose(sums, 1.0, atol=1e-6):
                raise RuntimeError("No pude reorientar FEVD para normalizar por shocks.")
        else:
            raise RuntimeError("No pude normalizar FEVD: eje de horizonte mal identificado.")

    # 5) Exportar FEVD para h=0..H
    recs_fevd = []
    for h in range(steps):
        for i, var in enumerate(vars_order):
            for j, shock in enumerate(vars_order):
                recs_fevd.append({"h": int(h), "variable": var, "shock": shock, "share": get(h, i, j)})

    fevd_df = pd.DataFrame(recs_fevd)
    fevd_parquet = out_rob / "fevd_baseline.parquet"
    try:
        fevd_df.to_parquet(fevd_parquet, index=False)
        fevd_path = fevd_parquet
    except Exception:
        fevd_csv = fevd_parquet.with_suffix(".csv")
        fevd_df.to_csv(fevd_csv, index=False)
        print(f"[WARN] Sin engine parquet; guardé CSV en: {fevd_csv}")
        fevd_path = fevd_csv

    return irf_path, fevd_path


def plot_irf_grid(var_fit, vars_order, H: int, out_png: Path):
    """Grilla k×k de IRFs (sin estilos ni colores fijos)."""
    irf_obj = var_fit.irf(H)
    orth = getattr(irf_obj, "orth_irfs", None)
    if orth is None:
        orth = irf_obj.irfs  # (H+1, k, k)

    H0 = orth.shape[0] - 1
    k = len(vars_order)
    t = np.arange(H0 + 1)

    fig, axes = plt.subplots(k, k, figsize=(3.2 * k, 2.6 * k), squeeze=False)
    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            ax.plot(t, orth[:, i, j])
            ax.axhline(0, linewidth=0.8)
            if i == k - 1:
                ax.set_xlabel("h (meses)")
            if j == 0:
                ax.set_ylabel(vars_order[i])
            ax.set_title(f"shock: {vars_order[j]}")

    fig.suptitle(f"IRF Cholesky: {', '.join(vars_order)}", y=1.02)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


# --------------------------
# Main
# --------------------------
def main():
    base = Path(__file__).resolve().parent

    # 1) Leer dataset transformado
    dfp = base / cfg.OUTDIR / "data" / "df_transformed.parquet"
    dfc = dfp.with_suffix(".csv")
    if dfp.exists():
        df = pd.read_parquet(dfp)
    elif dfc.exists():
        df = pd.read_csv(dfc, index_col=0, parse_dates=True)
    else:
        raise FileNotFoundError(f"Falta dataset: {dfp} o {dfc} — Corré 01_ingesta_y_transformacion.py")

    # 2) Orden e input
    vars_order = [v.lower() for v in cfg.ORDER]
    missing = [v for v in vars_order if v not in df.columns]
    if missing:
        raise ValueError(f"ORDER contiene columnas que no están en df: {missing}")
    df = df[vars_order].copy()

    # 3) Selección de p y ajuste
    p = select_lags(df, cfg.PMAX, cfg.CRIT)
    model = VAR(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(p)

    # 4) Diagnósticos y meta
    roots = [float(abs(r)) for r in fit.roots]
    resid = pd.DataFrame(fit.resid, index=df.index[fit.k_ar:], columns=df.columns)

    lj = {}; jb = {}
    for col in resid.columns:
        try:
            lb = acorr_ljungbox(resid[col], lags=min(12, max(1, len(resid)//5)), return_df=True)
            lj[col] = {"lb_stat": float(lb.iloc[-1]["lb_stat"]), "lb_pvalue": float(lb.iloc[-1]["lb_pvalue"])}
        except Exception:
            lj[col] = {"lb_stat": None, "lb_pvalue": None}
        try:
            jb_stat, jb_p, _, _ = jarque_bera(resid[col])
            jb[col] = {"jb_stat": float(jb_stat), "jb_pvalue": float(jb_p)}
        except Exception:
            jb[col] = {"jb_stat": None, "jb_pvalue": None}

    out_sum = base / cfg.OUTDIR / "summary"
    out_sum.mkdir(parents=True, exist_ok=True)
    meta = {
        "lags_p": int(p),
        "order": vars_order,
        "horizon": int(cfg.HORIZON),
        "stable": bool(np.all(np.array(roots) > 1.0)),
        "roots_modulus": roots,
        "ljung_box": lj,
        "jarque_bera": jb
    }
    (out_sum / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5) IRF + FEVD a disco
    out_rob = base / cfg.OUTDIR / "robustness"
    irf_path, fevd_path = export_irf_fevd(fit, vars_order, cfg.HORIZON, out_rob)
    print(f"[OK] IRF → {Path(irf_path).name} | FEVD → {Path(fevd_path).name}")

    # 6) Figura de IRFs (grilla)
    plot_irf_grid(fit, vars_order, cfg.HORIZON, base / cfg.OUTDIR / "plots" / "irf_grid.png")
    print(f"[OK] Grilla IRFs → out/plots/irf_grid.png")

    # =========================================================
    # 7) (NUEVO) Gráficos baseline adicionales (para tesis/paper)
    # =========================================================
    out_plots = base / cfg.OUTDIR / "plots"
    out_plots.mkdir(parents=True, exist_ok=True)

    # 7.1 Estabilidad: raíces y círculo unitario
    plot_roots_unit_circle(fit, out_plots / "baseline_roots_unit_circle.png")
    print("[OK] Raíces (estabilidad) → out/plots/baseline_roots_unit_circle.png")

    # 7.2 IRFs clave del modelo base
    plot_irf_single(fit, vars_order, cfg.HORIZON, "reer", "reer", out_plots / "baseline_irf_reer_to_reer.png")
    plot_irf_single(fit, vars_order, cfg.HORIZON, "reer", "ipc",  out_plots / "baseline_irf_reer_to_ipc.png")
    plot_irf_single(fit, vars_order, cfg.HORIZON, "reer", "emae", out_plots / "baseline_irf_reer_to_emae.png")
    print("[OK] IRFs clave → out/plots/baseline_irf_reer_to_{reer,ipc,emae}.png")

    # 7.3 Pass-through acumulado (REER -> IPC)
    plot_irf_cumulative(fit, vars_order, cfg.HORIZON, "reer", "ipc", out_plots / "baseline_cum_reer_to_ipc.png")
    print("[OK] IRF acumulada REER→IPC → out/plots/baseline_cum_reer_to_ipc.png")

    # 7.4 Diagnóstico: ACF de residuos
    plot_resid_acf_grid(resid, out_plots / "baseline_resid_acf.png", nlags=24)
    print("[OK] ACF residuos → out/plots/baseline_resid_acf.png")


if __name__ == "__main__":
    main()
