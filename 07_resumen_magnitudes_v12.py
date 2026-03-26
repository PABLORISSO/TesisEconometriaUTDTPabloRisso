# -*- coding: utf-8 -*-
"""
07_resumen_magnitudes_v12.py

Lee los IRFs de submuestras v12 (archivos irf_*_v12.csv en out/subsamples)
y construye un resumen "paper-ready" de magnitudes para:
  - IPC ← shock REER  (pass-through)
  - EMAE ← shock REER (canal real)

Métricas por régimen (0..H):
  - h0, h1
  - pico (en valor absoluto) y mes del pico
  - acumulado 0..H
  - disipa_h: primer h (desde el pico) donde |IRF| < 10% del |pico| (si existe)
  - p y nobs (si vienen en el CSV)

Outputs:
  - out/summary/magnitudes_v12.csv
  - out/summary/magnitudes_v12.xlsx  (si openpyxl está disponible)

Uso:
  python 07_resumen_magnitudes_v12.py
  python 07_resumen_magnitudes_v12.py --H 12 --shock reer --responses ipc emae
"""

from __future__ import annotations

from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd


def compute_metrics(df: pd.DataFrame, response: str, shock: str, H: int, disipa_frac: float = 0.10) -> dict:
    """Calcula métricas de IRF para un par (shock -> response) en h=0..H."""
    d = df[(df["variable"] == response) & (df["shock"] == shock)].copy()
    d = d.sort_values("h")
    d = d[d["h"].between(0, H)]

    if d.empty:
        return {
            "h0": np.nan,
            "h1": np.nan,
            "peak": np.nan,
            "h_peak": np.nan,
            "cum_0_H": np.nan,
            "disipa_h": np.nan,
        }

    h = d["h"].to_numpy(dtype=int)
    y = d["value"].to_numpy(dtype=float)

    # h=0 y h=1
    h0 = float(y[h == 0][0]) if (h == 0).any() else np.nan
    h1 = float(y[h == 1][0]) if (h == 1).any() else np.nan

    # pico en valor absoluto (útil si hay oscilaciones)
    idx_peak = int(np.argmax(np.abs(y)))
    peak = float(y[idx_peak])
    h_peak = int(h[idx_peak])

    # acumulado 0..H (suma discreta)
    cum = float(np.sum(y))

    # persistencia: primer h>=h_peak donde |y| cae por debajo de disipa_frac*|peak|
    disipa_h = np.nan
    thr = disipa_frac * abs(peak) if peak != 0 else 0.0
    for hh, yy in zip(h[idx_peak:], y[idx_peak:]):
        if abs(yy) < thr:
            disipa_h = int(hh)
            break

    return {
        "h0": h0,
        "h1": h1,
        "peak": peak,
        "h_peak": h_peak,
        "cum_0_H": cum,
        "disipa_h": disipa_h,
    }


def infer_tag_from_filename(path: Path) -> str:
    """Extrae un tag legible desde 'irf_<tag>_v12.csv'."""
    name = path.stem  # sin .csv
    if name.startswith("irf_"):
        name = name[len("irf_") :]
    if name.endswith("_v12"):
        name = name[: -len("_v12")]
    return name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="out", help="Carpeta OUTDIR (default: out)")
    ap.add_argument("--H", type=int, default=12, help="Horizonte máximo (default: 12)")
    ap.add_argument("--shock", default="reer", help="Nombre del shock (minúscula) (default: reer)")
    ap.add_argument("--responses", nargs="+", default=["ipc", "emae"], help="Respuestas (default: ipc emae)")
    ap.add_argument("--disipa-frac", type=float, default=0.10, help="Umbral de disipación como fracción del pico (default: 0.10)")
    ap.add_argument("--pattern", default="irf_*_v12.csv", help="Patrón a buscar dentro de out/subsamples")
    args = ap.parse_args(argv)

    base = Path(__file__).resolve().parent
    subs_dir = base / args.outdir / "subsamples"
    if not subs_dir.exists():
        print(f"[ERROR] No existe: {subs_dir}. ¿Corriste 05_submuestras_version12.py?", file=sys.stderr)
        return 2

    files = sorted(subs_dir.glob(args.pattern))
    if not files:
        print(f"[ERROR] No encontré archivos '{args.pattern}' en {subs_dir}", file=sys.stderr)
        return 2

    rows = []
    for f in files:
        df = pd.read_csv(f)
        # normalizar columnas esperadas
        for col in ["h", "variable", "shock", "value"]:
            if col not in df.columns:
                raise ValueError(f"Archivo {f.name} no tiene columna '{col}'. Columnas: {list(df.columns)}")

        # fuerza minúsculas por seguridad
        df["variable"] = df["variable"].astype(str).str.lower()
        df["shock"] = df["shock"].astype(str).str.lower()

        tag = infer_tag_from_filename(f)

        # meta opcional (si viene en el CSV)
        p_val = df["p"].iloc[0] if "p" in df.columns and len(df) else np.nan
        nobs_val = df["nobs"].iloc[0] if "nobs" in df.columns and len(df) else np.nan

        for resp in args.responses:
            metrics = compute_metrics(
                df=df,
                response=str(resp).lower(),
                shock=str(args.shock).lower(),
                H=int(args.H),
                disipa_frac=float(args.disipa_frac),
            )
            rows.append(
                {
                    "regimen": tag,
                    "response": str(resp).lower(),
                    "shock": str(args.shock).lower(),
                    "H": int(args.H),
                    "p": p_val,
                    "nobs": nobs_val,
                    **metrics,
                    "source_file": f.name,
                }
            )

    out_df = pd.DataFrame(rows).sort_values(["response", "regimen"]).reset_index(drop=True)

    out_sum = base / args.outdir / "summary"
    out_sum.mkdir(parents=True, exist_ok=True)

    out_csv = out_sum / "magnitudes_v12.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[OK] Guardé resumen → {out_csv}")

    # XLSX (opcional)
    out_xlsx = out_sum / "magnitudes_v12.xlsx"
    try:
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
            out_df.to_excel(xw, sheet_name="magnitudes", index=False)

            # hojas separadas por response (más cómodo para tesis)
            for resp in sorted(out_df["response"].unique()):
                d = out_df[out_df["response"] == resp].copy()
                d.to_excel(xw, sheet_name=f"{resp}_reer", index=False)

        print(f"[OK] Guardé Excel → {out_xlsx}")
    except Exception as e:
        print(f"[WARN] No pude exportar XLSX (openpyxl/permiso). Detalle: {e}")

    # Vista rápida en consola (tabla corta)
    show_cols = ["regimen", "response", "h0", "h1", "peak", "h_peak", "cum_0_H", "disipa_h", "p", "nobs"]
    print("\n[PREVIEW] magnitudes (top):")
    print(out_df[show_cols].to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())