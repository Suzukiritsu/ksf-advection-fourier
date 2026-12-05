"""Figure: the inviscid thick double shear layer at t = 4 pi, CFL 0.5, four kernels (results/e7_inviscid.png)."""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ks = ("bilinear", "gauss_ksf", "matern52_5h", "matern32_5h")
names = {"bilinear": "linear interpolation", "gauss_ksf": "KSF Gaussian (0.95 cells)", "matern52_5h": "Matérn-5/2 (5 cells)", "matern32_5h": "Matérn-3/2 (5 cells)"}
import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from e7_shear import initial_vorticity
ws = [np.load(f"results/e7_snapshots/{k}_N128_rho30_nu0_cfl0.5_T4pi.npy").astype(float) for k in ks]
w0max = float(np.abs(initial_vorticity(128, 30)).max())   # the actual initial peak
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
for a, k, w in zip(ax, ks, ws):
    a.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-w0max, vmax=w0max)
    a.set_title(f"{names[k]}\nmax|ω| / initial = {np.abs(w).max() / w0max:.2f}", fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig("results/e7_inviscid.png", dpi=80); print("results/e7_inviscid.png")
