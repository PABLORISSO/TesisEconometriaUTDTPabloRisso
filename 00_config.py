# -*- coding: utf-8 -*-
# === Config para usar el CSV YA EN VARIACIONES (MOM) ===
DATA_INFILE = r".\data\argentina_mom_manual.csv"
DATE_COL    = "fecha"
SEP         = ","
ENCODING    = "utf-8"
OUTDIR      = "out"

VARS   = ["REER", "IPC", "EMAE"]
ORDER  = ["REER", "IPC", "EMAE"]
TRANSFORM_MODE = "none"

START  = None
END    = None

PMAX   = 6
CRIT   = "bic"#estaba utilizando akaike "aic"#
HORIZON = 12

SPLITS = [("2017-02","2019-12","pre_2020"), ("2020-01","2025-04","post_2020")]
ROLLING_WINDOW = 24

POLICY_RATE_PATH = None
POLICY_DATE_COL  = "fecha"
POLICY_SEP       = ","
POLICY_ENCODING  = "utf-8"

# ==== Serie de SALARIOS (opcional) ====
SALARY_PATH         = None   # ej. r".\data\salarios.csv" o ruta absoluta
SALARY_DATE_COL     = "fecha"
SALARY_VALUE_COL    = "salario"
SALARY_SEP          = ","
SALARY_ENCODING     = "utf-8"
SALARY_TRANSFORM_MODE = "dlog*100"  # "dlog*100" | "pct*100" | "none"

# =========================================================
#  Submuestras / Regímenes de inflación (Sección 5)
#  Modo: "dates" usa SPLITS (como hoy)
#        "inflation_regime" genera SPLITS automáticamente desde IPC
# =========================================================

SPLIT_MODE = "inflation_regime"   # "dates" | "inflation_regime"

# Columna de inflación en df_transformed (tu pipeline la pasa a minúscula)
# En tu caso, ORDER = ["REER","IPC","EMAE"] -> luego el script usa lower() -> "ipc"
INFL_COL = "ipc"

# Suavizado: promedio móvil de 3 meses para definir el estado inflacionario
INFL_WINDOW = 3

# Evitar look-ahead: el régimen en t se define con info hasta t-1
INFL_SHIFT = 1

# Umbral: opción más defendible = "median"
# Alternativas:
#   - "q66" (alta = tercil superior, más contraste)
#   - número fijo (ej 0.04 si tu IPC MoM está en proporción; o 4.0 si está en %)
INFL_THRESHOLD = "median"

# Mínimo de meses consecutivos por régimen para estimar un VAR
# (evita tramos muy cortos que rompen la estimación con rezagos)
MIN_RUN = 18
