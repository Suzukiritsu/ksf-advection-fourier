"""Compare E7 runs with the spectral reference: relative L2 error of the vorticity at T (reference spectrally truncated
to the run's grid), and the number of vortex cores (local extrema of the vorticity beyond 40% of the reference's
extreme value, counted separately for each sign). Writes results/e7_summary.json and prints a table."""
import json, glob, os
import numpy as np


def truncate(w, N):
    M = w.shape[0]
    wh = np.fft.fftshift(np.fft.fft2(w)) / M**2
    c = M // 2
    sub = wh[c - N // 2:c + N // 2, c - N // 2:c + N // 2]
    return np.real(np.fft.ifft2(np.fft.ifftshift(sub)) * N**2)


def cores(w, thresh):
    n = 0
    for s in (1, -1):
        a = s * w
        nb = [np.roll(np.roll(a, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        is_max = np.all([a > b for b in nb], axis=0) & (a > thresh)
        n += int(is_max.sum())
    return n


rows = [json.loads(l) for l in open("results/e7_shear.jsonl")]
out = []
for r in rows:
    tag = f"{r['kernel']}_N{r['N']}_rho{int(r['rho'])}_nu{r['nu']:g}_cfl{r['cfl']:g}"
    refs = sorted(glob.glob(f"results/e7_snapshots/reference_M*_rho{int(r['rho'])}_nu{r['nu']:g}.npy"))
    snap = f"results/e7_snapshots/{tag}.npy"
    if not refs or not os.path.exists(snap):
        continue
    ref = np.load(refs[-1]).astype(float); w = np.load(snap).astype(float)
    refN = truncate(ref, r["N"])
    th = 0.4 * np.abs(ref).max()
    err = float(np.linalg.norm(w - refN) / np.linalg.norm(refN)) if np.isfinite(w).all() else float("inf")
    out.append({"tag": tag, **{k: r[k] for k in ("kernel", "N", "rho", "nu", "cfl")},
                "rel_L2_error": err, "cores": cores(w, th) if np.isfinite(w).all() else None,
                "cores_reference": cores(refN, th), "maxw_ratio_final": r["maxw_ratio_final"],
                "gridscale_enstrophy_share": r["gridscale_enstrophy_share"]})
json.dump(out, open("results/e7_summary.json", "w"), indent=1)
for o in sorted(out, key=lambda o: (o["rho"], o["nu"], o["cfl"], o["kernel"])):
    print(f"rho={o['rho']:<4g} nu={o['nu']:<7g} cfl={o['cfl']:<4g} {o['kernel']:<13s} L2err={o['rel_L2_error']:.3f} "
          f"cores={o['cores']} (ref {o['cores_reference']}) max|w| ratio={o['maxw_ratio_final']} "
          f"gridscale={o['gridscale_enstrophy_share']:.2e}")
