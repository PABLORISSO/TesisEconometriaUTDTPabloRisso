# -*- coding: utf-8 -*-
"""
08_bootstrap_irf_v12.py

Bootstrap / Resimulation de IRFs por régimen (v12) con statsmodels VARResults.irf_resim()
(Sims–Zha style simulation-based error bands)

Outputs:
- out/summary/irf_bands_v12.csv   (IRF + bandas percentiles por régimen, variable y shock)
- out/figures/irf_ipc_reer_bands_v12.png
- out/figures/irf_emae_reer_bands_v12.png

Uso:
  python 08_bootstrap_irf_v12.py
  python 08_bootstrap_irf_v12.py --repl 1000 --alpha 0.05 --H 12 --seed 123
"""

from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR

import importlib.util
spec = importlib.util.spec_from_file_location("cfg", str(Path(__file__).with_name("00_config.py")))
cfg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg)


def _month_end_period_to_ts(m: str) -> pd.Timestamp:
    return pd.Period(m, "M").to_timestamp("M")


def ensure_infl_12m(df: pd.DataFrame, ipc_col: str = "ipc", out_col: str = "infl_12m") -> pd.DataFrame:
    """infl_12m = suma móvil de 12 meses de IPC_mom (% mensual)."""
    if out_col in df.columns:
        return df
    if ipc_col not in df.columns:
        raise ValueError(f"No encuentro '{ipc_col}' para construir '{out_col}'.")
    df = df.copy()
    df[out_col] = df[ipc_col].rolling(12, min_periods=12).sum()
    return df


def build_inflation_regime_splits(df: pd.DataFrame, infl_col: str,
                                 window: int = 3, shift: int = 1,
                                 threshold="median", min_run: int = 18):
    """Igual lógica que en submuestras: MA(window) rezagada, umbral, tramos contiguos min_run."""
    x = df[infl_col].copy()
    s = x.rolling(window=window, min_periods=window).mean().shift(shift)

    if isinstance(threshold, (int, float)):
        c = float(threshold)
    else:
        thr = str(threshold).lower()
        if thr == "median":
            c = float(s.median(skipna=True))
        elif thr in ("q66", "p66"):
            c = float(s.quantile(2/3))
        elif thr in ("q60", "p60"):
            c = float(s.quantile(0.60))
        elif thr in ("q70", "p70"):
            c = float(s.quantile(0.70))
        else:
            raise ValueError(f"INFL_THRESHOLD inválido: {threshold}")

    regime = pd.Series(index=df.index, dtype="object")
    regime[s < c] = "low"
    regime[s >= c] = "high"
    regime = regime[regime.notna()]
    if regime.empty:
        return [], {"threshold": c}

    idx = regime.index.sort_values()
    splits = []
    start = idx[0]
    prev = idx[0]
    prev_reg = regime.loc[prev]

    def flush(run_start, run_end, run_reg):
        months = (pd.Period(run_end, "M") - pd.Period(run_start, "M")).n + 1
        if months >= min_run:
            tag = f"{run_reg}_{pd.Period(run_start,'M')}_{pd.Period(run_end,'M')}"
            splits.append((str(pd.Period(run_start,'M')), str(pd.Period(run_end,'M')), tag))

    for cur in idx[1:]:
        cur_reg = regime.loc[cur]
        contiguous = (pd.Period(cur, "M") - pd.Period(prev, "M")).n == 1
        if contiguous and (cur_reg == prev_reg):
            prev = cur
            continue
        flush(start, prev, prev_reg)
        start, prev, prev_reg = cur, cur, cur_reg
    flush(start, prev, prev_reg)

    return splits, {"threshold": c}


def select_lag(fit_data: pd.DataFrame, pmax: int, crit: str) -> int:
    """Selecciona rezagos, reduciendo pmax si es necesario para muestras chicas."""
    for pmax_try in range(pmax, 0, -1):
        try:
            sel = VAR(fit_data).select_order(pmax_try)
            p = sel.selected_orders.get(crit, None)
            if p is None or int(p) < 1:
                p = 1
            return int(p)
        except ValueError:
            continue
    raise RuntimeError("No se pudo seleccionar rezagos incluso con pmax=1")


def summarize_bands(sim_irfs: np.ndarray, alpha: float):
    """
    sim_irfs: (repl, steps+1, neqs, neqs)
    devuelve lower/upper percentiles
    """
    lo = np.quantile(sim_irfs, alpha/2, axis=0)
    hi = np.quantile(sim_irfs, 1 - alpha/2, axis=0)
    return lo, hi


def plot_compare_with_bands(df_bands: pd.DataFrame, response: str, shock: str, outpath: Path):
    """
    df_bands columns:
      regime, h, variable, shock, irf, lower, upper
    """
    d = df_bands[(df_bands["variable"] == response) & (df_bands["shock"] == shock)].copy()
    if d.empty:
        print(f"[WARN] No hay datos para plot {response}<-{shock}")
        return

    plt.figure()

    for reg in sorted(d["regime"].unique()):
        dr = d[d["regime"] == reg].sort_values("h")
        line, = plt.plot(dr["h"], dr["irf"], label=reg)
        # usar el color default de la línea (sin elegir manualmente)
        c = line.get_color()
        plt.fill_between(dr["h"], dr["lower"], dr["upper"], alpha=0.2, color=c)

    plt.axhline(0)
    plt.xlabel("Meses (h)")
    plt.ylabel(f"Respuesta de {response.upper()} a shock {shock.upper()}")
    plt.title(f"IRF con bandas (resimulation): {response.upper()} \u2190 {shock.upper()}")
    plt.legend()

    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[OK] Figura → {outpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=getattr(cfg, "OUTDIR", "out"))
    ap.add_argument("--H", type=int, default=int(getattr(cfg, "HORIZON", 12)))
    ap.add_argument("--repl", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05)  # 95% bands
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    base = Path(__file__).resolve().parent

    # -------- Load transformed dataset ----------
    dfp = base / args.outdir / "data" / "df_transformed.parquet"
    dfc = dfp.with_suffix(".csv")
    if dfp.exists():
        df = pd.read_parquet(dfp)
    elif dfc.exists():
        df = pd.read_csv(dfc, index_col=0, parse_dates=True)
    else:
        raise FileNotFoundError("Falta df_transformed. Corré 01_ingesta_y_transformacion.py primero.")

    # -------- Prepare variables ----------
    order = [v.lower() for v in cfg.ORDER]
    for v in order:
        if v not in df.columns:
            raise ValueError(f"Falta columna '{v}' en df_transformed. Columnas: {list(df.columns)}")

    df = ensure_infl_12m(df, ipc_col="ipc", out_col="infl_12m")

    # -------- Load splits (prefer the ones you already generated) ----------
    subs_dir = base / args.outdir / "subsamples"
    splits_file = subs_dir / "splits_version12.csv"
    if splits_file.exists():
        s_df = pd.read_csv(splits_file)
        splits = [(r["start"], r["end"], r["tag"]) for _, r in s_df.iterrows()]
        print(f"[INFO] Usando splits existentes: {splits_file}")
    else:
        infl_col = str(getattr(cfg, "INFL_COL", "infl_12m")).lower()
        if infl_col == "ipc":
            infl_col = "infl_12m"
        splits, meta = build_inflation_regime_splits(
            df=df,
            infl_col=infl_col,
            window=int(getattr(cfg, "INFL_WINDOW", 3)),
            shift=int(getattr(cfg, "INFL_SHIFT", 1)),
            threshold=getattr(cfg, "INFL_THRESHOLD", "median"),
            min_run=int(getattr(cfg, "MIN_RUN", 18)),
        )
        print(f"[INFO] Splits generados (c={meta['threshold']:.4f}) → {len(splits)} tramos")

    if not splits:
        raise RuntimeError("No hay splits para estimar.")

    # -------- Estimate per split + resim bands ----------
    crit = str(getattr(cfg, "CRIT", "bic")).lower()
    pmax = int(getattr(cfg, "PMAX", 6))

    rows = []
    np.random.seed(args.seed)

    for start, end, tag in splits:
        start_ts = _month_end_period_to_ts(start)
        end_ts = _month_end_period_to_ts(end)

        dfs = df.loc[(df.index >= start_ts) & (df.index <= end_ts)].copy()
        X = dfs[order].dropna()
        if len(X) < 20:
            print(f"[WARN] {tag}: muy pocas obs ({len(X)}). Salteo.")
            continue

        p = select_lag(X, pmax=pmax, crit=crit)
        fit = VAR(X).fit(p)

        # point IRF (orth)
        irf = fit.irf(args.H)
        orth = getattr(irf, "orth_irfs", None)
        if orth is None:
            orth = irf.irfs

        # sims (Sims–Zha)
        sims = fit.irf_resim(orth=True, repl=args.repl, steps=args.H, seed=args.seed)
        # sims shape: (repl, steps+1, neqs, neqs)
        lo, hi = summarize_bands(sims, alpha=args.alpha)

        for h in range(orth.shape[0]):
            for i, var in enumerate(order):
                for j, shock in enumerate(order):
                    rows.append({
                        "regime": tag,
                        "h": int(h),
                        "variable": var,
                        "shock": shock,
                        "irf": float(orth[h, i, j]),
                        "lower": float(lo[h, i, j]),
                        "upper": float(hi[h, i, j]),
                        "p": int(p),
                        "nobs": int(fit.nobs),
                        "crit": crit,
                        "repl": int(args.repl),
                        "alpha": float(args.alpha),
                    })

        print(f"[OK] {tag}: estimado VAR({p}) nobs={fit.nobs} (crit={crit})")

    if not rows:
        raise RuntimeError("No se generaron bandas. Revisá splits u observaciones.")

    out_df = pd.DataFrame(rows)

    out_sum = base / args.outdir / "summary"
    out_sum.mkdir(parents=True, exist_ok=True)
    out_csv = out_sum / "irf_bands_v12.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[OK] Bandas guardadas → {out_csv}")

    # -------- Figures (paper-ready) ----------
    out_fig = base / args.outdir / "figures"
    plot_compare_with_bands(out_df, response="ipc", shock="reer", outpath=out_fig / "irf_ipc_reer_bands_v12.png")
    plot_compare_with_bands(out_df, response="emae", shock="reer", outpath=out_fig / "irf_emae_reer_bands_v12.png")


if __name__ == "__main__":
    main()