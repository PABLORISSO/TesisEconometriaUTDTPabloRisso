# -*- coding: utf-8 -*-
"""
05_submuestras_version12.py

Objetivo:
- Generar submuestras contiguas por régimen inflacionario usando una medida MÁS PERSISTENTE:
  infl_12m = suma móvil de 12 meses de IPC_mom (en %).
- Mantiene: MA(window) + shift(avoid look-ahead) + threshold(median/q66) + MIN_RUN.
- Estima VAR por tramo y exporta IRFs ortogonalizadas (Cholesky) a out/subsamples.

Requisitos:
- Haber corrido 01_ingesta_y_transformacion.py (genera out/data/df_transformed.parquet o .csv)
- 00_config.py en la misma carpeta (usa OUTDIR, ORDER, PMAX, CRIT, HORIZON, etc.)
"""

from pathlib import Path
import pandas as pd
from statsmodels.tsa.api import VAR

import importlib.util
spec = importlib.util.spec_from_file_location("cfg", str(Path(__file__).with_name("00_config.py")))
cfg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg)


def build_inflation_regime_splits(df, infl_col, window=3, shift=1,
                                 threshold="median", min_run=18):
    """
    Genera lista de (start, end, tag) con tramos CONTIGUOS por régimen (low/high),
    evitando "agujeros" temporales.

    state:
      s_t = MA(window) de infl_col, con shift(shift) para evitar look-ahead.
    regla:
      low si s_t < c, high si s_t >= c
    """
    if infl_col not in df.columns:
        raise ValueError(f"Inflation column '{infl_col}' no existe en df. Columnas: {list(df.columns)}")

    x = df[infl_col].copy()

    # state variable suavizada + rezago para evitar look-ahead
    s = x.rolling(window=window, min_periods=window).mean().shift(shift)

    # umbral
    if isinstance(threshold, (int, float)):
        c = float(threshold)
    else:
        thr = str(threshold).lower()
        if thr == "median":
            c = float(s.median(skipna=True))
        elif thr in ("q66", "p66", "tercil", "tercil_superior"):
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

    # quedate solo con meses donde el state existe
    regime = regime[regime.notna()]
    if regime.empty:
        return [], {"threshold": c}

    idx = regime.index.sort_values()

    splits = []
    start = idx[0]
    prev = idx[0]
    prev_reg = regime.loc[prev]

    def flush_run(run_start, run_end, run_reg):
        months = (pd.Period(run_end, "M") - pd.Period(run_start, "M")).n + 1
        if months >= min_run:
            tag = f"{run_reg}_{pd.Period(run_start,'M')}_{pd.Period(run_end,'M')}"
            splits.append((str(pd.Period(run_start, "M")), str(pd.Period(run_end, "M")), tag))

    for cur in idx[1:]:
        cur_reg = regime.loc[cur]
        contiguous = (pd.Period(cur, "M") - pd.Period(prev, "M")).n == 1

        if contiguous and (cur_reg == prev_reg):
            prev = cur
            continue

        flush_run(start, prev, prev_reg)
        start, prev, prev_reg = cur, cur, cur_reg

    flush_run(start, prev, prev_reg)
    return splits, {"threshold": c}


def _month_end_period_to_ts(m: str) -> pd.Timestamp:
    """Convierte 'YYYY-MM' a timestamp fin de mes, consistente con tu índice."""
    return pd.Period(m, "M").to_timestamp("M")


def ensure_infl_12m(df: pd.DataFrame, ipc_col: str = "ipc", out_col: str = "infl_12m") -> pd.DataFrame:
    """
    Crea infl_12m = suma móvil de 12 meses de IPC_mom (en %).
    - Si IPC_mom está en % mensual (como tu CSV), la suma es una aproximación útil a inflación anual.
    - No altera IPC ni el resto del VAR: solo crea el "state" de régimen.
    """
    if out_col in df.columns:
        return df
    if ipc_col not in df.columns:
        raise ValueError(f"No encuentro '{ipc_col}' para construir '{out_col}'. Columnas: {list(df.columns)}")

    df = df.copy()
    df[out_col] = df[ipc_col].rolling(window=12, min_periods=12).sum()
    return df


def main():
    base = Path(__file__).resolve().parent

    # ---- cargar dataset transformado ----
    dfp = base / cfg.OUTDIR / "data" / "df_transformed.parquet"
    dfc = dfp.with_suffix(".csv")
    if dfp.exists():
        df = pd.read_parquet(dfp)
    elif dfc.exists():
        df = pd.read_csv(dfc, index_col=0, parse_dates=True)
    else:
        raise FileNotFoundError("Falta df_transformed. Corré 01_ingesta_y_transformacion.py primero.")

    # ---- orden de variables (VAR) ----
    order = [v.lower() for v in cfg.ORDER]
    missing = [v for v in order if v not in df.columns]
    if missing:
        raise ValueError(f"ORDER contiene columnas que no están en df: {missing}. Columnas: {list(df.columns)}")

    # ---- output ----
    outdir = base / cfg.OUTDIR / "subsamples"
    outdir.mkdir(parents=True, exist_ok=True)

    # =========================================================
    # Regímenes (versión 12m): definimos infl_12m y partimos por umbral
    # =========================================================
    # 1) Construimos infl_12m a partir de IPC_mom
    df = ensure_infl_12m(df, ipc_col="ipc", out_col="infl_12m")

    # 2) Parámetros desde cfg (con defaults razonables)
    #    - por defecto: infl_col="infl_12m"
    infl_col = str(getattr(cfg, "INFL_COL", "infl_12m")).lower()
    if infl_col == "ipc":
        # protección: si te olvidaste de cambiar INFL_COL, forzamos versión 12m
        infl_col = "infl_12m"

    window = int(getattr(cfg, "INFL_WINDOW", 3))
    shift = int(getattr(cfg, "INFL_SHIFT", 1))
    threshold = getattr(cfg, "INFL_THRESHOLD", "median")
    min_run = int(getattr(cfg, "MIN_RUN", 18))

    splits, meta_reg = build_inflation_regime_splits(
        df=df,
        infl_col=infl_col,
        window=window,
        shift=shift,
        threshold=threshold,
        min_run=min_run,
    )

    if not splits:
        raise RuntimeError(
            "No se generaron tramos por régimen (splits vacíos). "
            "Probá bajar MIN_RUN, aumentar INFL_WINDOW, o revisar que infl_12m tenga datos suficientes."
        )

    print(f"[INFO] Regímenes por '{infl_col}' con MA({window}) shift({shift}) threshold={threshold} "
          f"(c={meta_reg['threshold']:.4f}) MIN_RUN={min_run}")
    print(f"[INFO] Tramos generados: {len(splits)}")
    for s, e, t in splits:
        print(f"  - {t}: {s}..{e}")

    # Guardar un resumen simple de splits (para auditoría/paper)
    splits_df = pd.DataFrame([{"start": s, "end": e, "tag": t} for s, e, t in splits])
    splits_path = outdir / "splits_version12.csv"
    splits_df.to_csv(splits_path, index=False, encoding="utf-8")
    print(f"[OK] Guardé splits → {splits_path}")

    # =========================================================
    # Loop principal: VAR por tramo + IRFs
    # =========================================================
    for start, end, tag in splits:
        start_ts = _month_end_period_to_ts(start)
        end_ts = _month_end_period_to_ts(end)

        dfs = df.loc[(df.index >= start_ts) & (df.index <= end_ts)].copy()
        if dfs.empty:
            print(f"[WARN] Submuestra vacía: {tag} ({start}..{end})")
            continue

        X = dfs[order].copy()

        # dropna (incluye la pérdida inicial de infl_12m si la columna existiera)
        n0 = len(X)
        X = X.dropna()
        if len(X) < n0:
            print(f"[WARN] {tag}: dropna() eliminó {n0 - len(X)} filas por NaNs.")

        if len(X) <= max(10, 3 * int(getattr(cfg, "PMAX", 6))):
            print(f"[WARN] {tag}: muy pocas observaciones ({len(X)}). Salteo.")
            continue

        # seleccionar rezagos con el mismo criterio que VAR base
        # (si la submuestra es corta, reducimos PMAX hasta que sea estimable)
        pmax_cfg = int(getattr(cfg, "PMAX", 6))
        crit = str(getattr(cfg, "CRIT", "aic")).lower()

        sel = None
        pmax_used = None
        for pmax_try in range(pmax_cfg, 0, -1):
            try:
                sel = VAR(X).select_order(pmax_try)
                pmax_used = pmax_try
                break
            except ValueError:
                continue

        if sel is None:
            print(f"[WARN] {tag}: no se pudo seleccionar rezagos (muestra muy chica). Salteo.")
            continue

        p = sel.selected_orders.get(crit, 2)
        if p is None or int(p) < 1:
            p = min(2, pmax_used)
        p = int(p)

        fit = VAR(X).fit(p)

        # IRFs ortogonalizadas
        H = int(getattr(cfg, "HORIZON", 12))
        irf = fit.irf(H)
        orth = getattr(irf, "orth_irfs", None)
        if orth is None:
            orth = irf.irfs  # fallback

        recs = []
        for h in range(orth.shape[0]):
            for i, var in enumerate(order):
                for j, shock in enumerate(order):
                    recs.append({
                        "h": int(h),
                        "variable": var,
                        "shock": shock,
                        "value": float(orth[h, i, j]),
                        "tag": tag,
                        "p": p,
                        "nobs": int(fit.nobs),
                    })

        out_df = pd.DataFrame(recs)
        out_p = outdir / f"irf_{tag}_v12.parquet"
        try:
            out_df.to_parquet(out_p, index=False)
            print(f"[OK] {tag}: IRF v12 → {out_p.name} (p={p}, pmax_used={pmax_used}, nobs={fit.nobs})")
        except Exception:
            out_csv = out_p.with_suffix(".csv")
            out_df.to_csv(out_csv, index=False)
            print(f"[WARN] Sin engine parquet; guardé CSV en: {out_csv}")

    print("[OK] Submuestras v12 listas en out/subsamples")


if __name__ == "__main__":
    main()