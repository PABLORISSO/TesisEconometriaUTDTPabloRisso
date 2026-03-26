import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent
outdir = base / "out" / "subsamples"

high = pd.read_csv(outdir / "irf_high_2022-05_2025-04_v12.csv")
low = pd.read_csv(outdir / "irf_low_2020-03_2022-04_v12.csv")

# IPC response to REER shock
high_irf = high[(high["variable"]=="ipc") & (high["shock"]=="reer")].sort_values("h")
low_irf = low[(low["variable"]=="ipc") & (low["shock"]=="reer")].sort_values("h")

# acumulado
high_irf["cum"] = high_irf["value"].cumsum()
low_irf["cum"] = low_irf["value"].cumsum()

plt.figure()

plt.plot(high_irf["h"], high_irf["cum"], label="High inflation")
plt.plot(low_irf["h"], low_irf["cum"], label="Low inflation")

plt.axhline(0)

plt.xlabel("Months")
plt.ylabel("Accumulated pass-through")
plt.title("Accumulated Exchange Rate Pass-Through")

plt.legend()

outfig = base / "out" / "figures"
outfig.mkdir(parents=True, exist_ok=True)

plt.savefig(outfig / "pass_through_acumulado_v12.png", dpi=300, bbox_inches="tight")
print(f"[OK] Figura guardada → {outfig / 'pass_through_acumulado_v12.png'}")

plt.show()