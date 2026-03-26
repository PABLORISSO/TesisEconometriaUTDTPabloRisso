# -*- coding: utf-8 -*-
import pandas as pd, numpy as np
from pathlib import Path

# Cargar config
import importlib.util
spec = importlib.util.spec_from_file_location("cfg", str(Path(__file__).with_name("00_config.py")))
cfg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg)

def to_month_end(s):
    # ISO primero, luego fallback dayfirst
    d = pd.to_datetime(s, errors="coerce", format="%Y-%m-%d")
    if d.isna().all():
        d = pd.to_datetime(s, errors="coerce", dayfirst=True)
    if d.isna().all():
        raise ValueError("No pude parsear fechas; revisá DATE_COL/SEP/ENCODING.")
    return d.dt.to_period("M").dt.to_timestamp("M")

def standardize_names(df):
    df2 = df.copy()
    df2.columns = [str(c).strip().lower() for c in df2.columns]
    return df2

def main():
    base = Path(__file__).resolve().parent
    infile = Path(cfg.DATA_INFILE)
    if not infile.is_absolute():
        infile = base / infile
    if not infile.exists():
        raise FileNotFoundError(f"No existe DATA_INFILE: {infile}")

    if infile.suffix.lower() in [".csv", ".txt"]:
        try:
            df = pd.read_csv(infile, sep=cfg.SEP, encoding=cfg.ENCODING)
        except Exception:
            df = pd.read_csv(infile, sep=None, engine="python", encoding=cfg.ENCODING, on_bad_lines="skip")
    elif infile.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(infile)
    elif infile.suffix.lower() == ".parquet":
        df = pd.read_parquet(infile)
    else:
        raise ValueError("Formato no soportado. Usá CSV/XLSX/PARQUET.")

    df = standardize_names(df)
    date_col = cfg.DATE_COL.lower() if cfg.DATE_COL else None
    if date_col is None or date_col not in df.columns:
        raise ValueError(f"DATE_COL '{cfg.DATE_COL}' no existe en columnas: {list(df.columns)}")

    idx = to_month_end(df[date_col])
    df = df.set_index(idx).drop(columns=[date_col]).sort_index()

    vars_list = [v.lower() for v in cfg.VARS]
    missing = [v for v in vars_list if v not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas {missing}. Disponibles: {list(df.columns)}")
    dfv = df[vars_list].copy()

    if cfg.START:
        dfv = dfv.loc[dfv.index >= pd.Period(cfg.START, "M").to_timestamp("M")]
    if cfg.END:
        dfv = dfv.loc[dfv.index <= pd.Period(cfg.END, "M").to_timestamp("M")]

    mode = cfg.TRANSFORM_MODE.lower()
    if mode in ["dlog*100","logdiff*100","dlog"]:
        for v in vars_list:
            if (dfv[v] <= 0).any():
                raise ValueError(f"La serie '{v}' tiene valores <=0; no puedo aplicar log. Usá TRANSFORM_MODE='pct*100' o 'none'.")
            dfv[v] = np.log(dfv[v]).diff() * 100.0
        dfv = dfv.dropna()
    elif mode in ["pct*100","pct_change*100","dpct*100"]:
        for v in vars_list:
            dfv[v] = dfv[v].pct_change() * 100.0
        dfv = dfv.dropna()
    elif mode in ["none","raw"]:
        pass
    else:
        raise ValueError(f"TRANSFORM_MODE no reconocido: {cfg.TRANSFORM_MODE}")

    outdir = base / cfg.OUTDIR / "data"
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / "df_transformed.parquet"
    try:
        dfv.to_parquet(out_path)
        print(f"[OK] Guardado dataset transformado (parquet): {out_path}  (shape={dfv.shape})")
    except Exception:
        csv_path = out_path.with_suffix(".csv")
        dfv.to_csv(csv_path)
        print(f"[WARN] Sin engine parquet; guardé CSV en: {csv_path}  (shape={dfv.shape})")

if __name__ == "__main__":
    main()
