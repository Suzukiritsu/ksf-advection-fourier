"""Robust comparison of E7 runs with the spectral reference (replaces the local-extremum count of e7_analyze.py):
large-scale error (|k| <= N/4), grid-scale share of enstrophy (|k| > N/3) relative to the reference's, and vortex
regions (connected sets where the lightly smoothed |w| exceeds half the reference's maximum, area >= 6 cells)."""
import json, glob
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def truncate(w, N):
    M = w.shape[0]; wh = np.fft.fftshift(np.fft.fft2(w)) / M**2; c = M // 2
    return np.real(np.fft.ifft2(np.fft.ifftshift(wh[c - N//2:c + N//2, c - N//2:c + N//2])) * N**2)
def kmag(N):
    k = np.fft.fftfreq(N, 1.0 / N); return np.sqrt(k[:, None]**2 + k[None, :]**2)
def lowpass(w, frac):
    N = w.shape[0]; wh = np.fft.fft2(w); wh[kmag(N) > frac * N] = 0; return np.real(np.fft.ifft2(wh))
def gridshare(w):
    N = w.shape[0]; e = np.abs(np.fft.fft2(w))**2; return float(e[kmag(N) > N / 3].sum() / e.sum())
def regions(w, thr):
    s = ndimage.gaussian_filter(np.abs(w), 1.5, mode="wrap")
    lab, n = ndimage.label(s > thr)
    sizes = ndimage.sum(np.ones_like(s), lab, range(1, n + 1))
    return int((np.asarray(sizes) >= 6).sum())

rows = {}
for l in open("results/e7_shear.jsonl"):
    r = json.loads(l); rows[(r["kernel"], r["rho"], r["nu"], r["cfl"])] = r
out = []
for (k, rho, nu, cfl), r in sorted(rows.items(), key=lambda t: (t[0][1], t[0][2], t[0][3], t[0][0])):
    N = r["N"]; tag = f"{k}_N{N}_rho{int(rho)}_nu{nu:g}_cfl{cfl:g}"
    ref = truncate(np.load(glob.glob(f"results/e7_snapshots/reference_M256_rho{int(rho)}_nu{nu:g}.npy")[0]).astype(float), N)
    w = np.load(f"results/e7_snapshots/{tag}.npy").astype(float)
    thr = 0.5 * np.abs(ref).max()
    o = {"tag": tag, "kernel": k, "rho": rho, "nu": nu, "cfl": cfl,
         "largescale_rel_error": float(np.linalg.norm(lowpass(w, 0.25) - lowpass(ref, 0.25)) / np.linalg.norm(lowpass(ref, 0.25))),
         "gridscale_share": gridshare(w), "gridscale_share_reference": gridshare(ref),
         "regions": regions(w, thr), "regions_reference": regions(ref, thr),
         "peak_ratio": float(np.abs(w).max() / np.abs(ref).max())}
    out.append(o)
    print(f"rho={rho:<3g} nu={nu:<6g} cfl={cfl:<4g} {k:<12s} large-scale err {o['largescale_rel_error']:.3f}  "
          f"grid-scale {o['gridscale_share']:.1e} (ref {o['gridscale_share_reference']:.1e})  regions {o['regions']} (ref {o['regions_reference']})  "
          f"peak/ref {o['peak_ratio']:.2f}")
json.dump(out, open("results/e7_summary.json", "w"), indent=1)
# figure: the thin layer at nu = 1e-4, CFL 1
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
ref = truncate(np.load("results/e7_snapshots/reference_M256_rho80_nu0.0001.npy").astype(float), 128)
panels = [("reference (spectral, 256²)", ref)] + [(k, np.load(f"results/e7_snapshots/{k}_N128_rho80_nu0.0001_cfl1.npy")) for k in ("bilinear", "gauss_ksf", "matern52_5h", "matern32_5h")]
v = np.abs(ref).max()
for a, (t, w) in zip(ax, panels):
    a.imshow(np.asarray(w).T, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v); a.set_title(t, fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig("results/e7_thin_nu1e-4.png", dpi=80)
print("figure: results/e7_thin_nu1e-4.png")
