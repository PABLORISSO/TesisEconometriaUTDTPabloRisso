# -*- coding: utf-8 -*-
from pathlib import Path
import pandas as pd
from statsmodels.tsa.api import VAR

import importlib.util
spec = importlib.util.spec_from_file_location("cfg", str(Path(__file__).with_name("00_config.py")))
cfg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg)


def build_inflation_regime_splits(df, infl_col, window=3, shift=1,
                                  threshold="median", min_run=18):
    """
    Genera lista de (start, end, tag) con tramos CONTIGUOS por régimen
    (alta/baja inflación) para estimar VAR sin "agujeros" temporales.

    state:
      s_t = MA(window) de infl_col, con shift(shift) para evitar look-ahead.
    regla:
      low si s_t < c, high si s_t >= c
    """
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
        else:
            raise ValueError(f"INFL_THRESHOLD inválido: {threshold}")

    regime = pd.Series(index=df.index, dtype="object")
    regime[s < c] = "low"
    regime[s >= c] = "high"

    # quedate solo con meses donde el state existe
    regime = regime[regime.notna()]
    if regime.empty:
        return []

    idx = regime.index.sort_values()

    splits = []
    start = idx[0]
    prev = idx[0]
    prev_reg = regime.loc[prev]

    def flush_run(run_start, run_end, run_reg):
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

        flush_run(start, prev, prev_reg)
        start, prev, prev_reg = cur, cur, cur_reg

    flush_run(start, prev, prev_reg)
    return splits


def _month_end_period_to_ts(m):
    """Convierte 'YYYY-MM' a timestamp fin de mes, consistente con tu filtro actual."""
    return pd.Period(m, "M").to_timestamp("M")


def main():
    base = Path(__file__).resolve().parent

    # ---- cargar dataset ----
    dfp = base / cfg.OUTDIR / "data" / "df_transformed.parquet"
    dfc = dfp.with_suffix(".csv")
    if dfp.exists():
        df = pd.read_parquet(dfp)
    elif dfc.exists():
        df = pd.read_csv(dfc, index_col=0, parse_dates=True)
    else:
        raise FileNotFoundError("Falta df_transformed. Corré 01 y 02 primero.")

    # ---- orden de variables ----
    order = [v.lower() for v in cfg.ORDER]
    missing = [v for v in order if v not in df.columns]
    if missing:
        raise ValueError(f"ORDER contiene columnas que no están en df: {missing}. "
                         f"Columnas disponibles: {list(df.columns)}")

    # ---- output ----
    outdir = base / cfg.OUTDIR / "subsamples"
    outdir.mkdir(parents=True, exist_ok=True)

    # --------------------------
    # SPLITS: fechas vs regímenes de inflación
    # --------------------------
    mode = getattr(cfg, "SPLIT_MODE", "dates")

    if mode == "inflation_regime":
        infl_col = getattr(cfg, "INFL_COL", "ipc").lower()
        if infl_col not in df.columns:
            raise ValueError(f"INFL_COL='{infl_col}' no está en df. Columnas: {list(df.columns)}")

        splits = build_inflation_regime_splits(
            df=df,
            infl_col=infl_col,
            window=getattr(cfg, "INFL_WINDOW", 3),
            shift=getattr(cfg, "INFL_SHIFT", 1),
            threshold=getattr(cfg, "INFL_THRESHOLD", "median"),
            min_run=getattr(cfg, "MIN_RUN", 18),
        )

        if not splits:
            raise RuntimeError(
                "No se generaron tramos por régimen (splits vacíos). "
                "Revisá INFL_WINDOW/SHIFT/MIN_RUN o la serie IPC."
            )

        print(f"[INFO] SPLIT_MODE=inflation_regime → {len(splits)} tramos generados:")
        for s, e, t in splits:
            print(f"  - {t}: {s}..{e}")

    else:
        splits = getattr(cfg, "SPLITS", None)
        if not splits:
            raise RuntimeError("SPLIT_MODE=dates pero cfg.SPLITS está vacío/no definido.")
        print(f"[INFO] SPLIT_MODE=dates → usando cfg.SPLITS ({len(splits)} tramos)")

    # --------------------------
    # Loop principal
    # --------------------------
    for start, end, tag in splits:
        start_ts = _month_end_period_to_ts(start)
        end_ts   = _month_end_period_to_ts(end)

        dfs = df.loc[(df.index >= start_ts) & (df.index <= end_ts)].copy()

        if dfs.empty:
            print(f"[WARN] Submuestra vacía: {tag} ({start}..{end})")
            continue

        # recortar columnas en orden
        X = dfs[order].copy()

        # chequeo NaNs (por si la state variable dejó tramos cortados)
        n0 = len(X)
        X = X.dropna()
        if len(X) < n0:
            print(f"[WARN] {tag}: dropna() eliminó {n0 - len(X)} filas por NaNs.")

        if len(X) <= max(10, 3 * getattr(cfg, "PMAX", 6)):
            print(f"[WARN] {tag}: muy pocas observaciones ({len(X)}). Salteo.")
            continue

        # seleccionar rezagos con mismo criterio que el VAR base
        sel = VAR(X).select_order(getattr(cfg, "PMAX", 6))
        crit = str(getattr(cfg, "CRIT", "aic")).lower()
        p = sel.selected_orders.get(crit, 2)
        if p is None or int(p) < 1:
            p = 2
        p = int(p)

        # estimar VAR
        fit = VAR(X).fit(p)

        # IRFs
        irf = fit.irf(getattr(cfg, "HORIZON", 12))
        orth = getattr(irf, "orth_irfs", None)
        if orth is None:
            orth = irf.irfs

        recs = []
        for h in range(orth.shape[0]):
            for i, var in enumerate(order):
                for j, shock in enumerate(order):
                    recs.append({
                        "h": int(h),
                        "variable": var,
                        "shock": shock,
                        "value": float(orth[h, i, j])
                    })

        _df = pd.DataFrame(recs)
        _p = outdir / f"irf_{tag}.parquet"
        try:
            _df.to_parquet(_p, index=False)
        except Exception:
            _csv = _p.with_suffix(".csv")
            _df.to_csv(_csv, index=False)
            print(f"[WARN] Sin engine parquet; guardé CSV en: {_csv}")

    print("[OK] Submuestras listas en out/subsamples")


if __name__ == "__main__":
    main()
