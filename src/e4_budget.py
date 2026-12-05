"""E4 budget per benchmark; E5 nugget limits and refinement; E6 what empirical Bayes / Kernel Flows would pick.
Writes results/e4_budget.json, results/e5_nugget.json, results/e6_selection.json."""
import json, sys, numpy as np
sys.path.insert(0, 'src'); from ksfstep import *

def lam_grid(kfun, n, d):
    g = np.arange(n); g = np.minimum(g, n - g).astype(float)
    R = np.sqrt(sum(np.meshgrid(*([g**2] * d), indexing='ij')))
    return np.real(np.fft.fftn(kfun(R)))
mat = lambda nu, s2, ell: (lambda r: s2 * ({1.5: (1 + np.sqrt(3)*r/ell), 2.5: (1 + np.sqrt(5)*r/ell + 5*r**2/(3*ell**2))}[nu]) * np.exp(-np.sqrt(2*nu)*r/ell))
gau = lambda s2, ell: (lambda r: s2 * np.exp(-r**2 / (2*ell**2)))

# ---------- E4: kernel damping per step vs the viscous step, per benchmark, along the x-axis ----------
# grid units h = 1; spectral densities of the isotropic kernels in d dims (normalisation cancels in T without nugget)
def T_axis(spec, d, theta, frac, M=10):
    N = 256; kx = int(round(frac * N / 2)); kv = np.zeros(d); kv[0] = kx
    def cfn(kvec):
        w2 = ((np.asarray(kvec, float) * TWO_PI / N) ** 2).sum(axis=-1)
        return spec(w2)
    th = np.zeros(d); th[0] = theta
    return transfer_nd(cfn, N, kv, th, 0.0, M=M if d == 2 else 5)
benchmarks = {
    "energy_spectrum": dict(d=2, h=TWO_PI/150, nu=1e-3, dt=0.01, kernel=("gauss", 0.955), U=None),
    "merging_vortices": dict(d=2, h=np.pi/120, nu=1e-3, dt=0.01, kernel=("gauss", 0.955), U=None),
    "cylinder": dict(d=2, h=4/180, nu=0.002, dt=0.001, kernel=("matern", 9.9), U=1.0),
    "sphere": dict(d=3, h=4/180, nu=3.4e-4, dt=0.01, kernel=("matern", 5.4), U=1.0)}
out4 = {}
for name, b in benchmarks.items():
    d = b["d"]; kind, cells = b["kernel"]
    spec = (lambda w2, c=cells: np.exp(-0.5 * c**2 * w2)) if kind == "gauss" else (lambda w2, c=cells, d=d: (5.0/c**2 + w2) ** (-(2.5 + d/2)))
    thetas = [0.5] if b["U"] is None else [(b["U"] * b["dt"] / b["h"]) % 1.0, 0.5]
    rows = []
    for th in thetas:
        for frac in (0.25, 0.5, 0.75, 0.9, 1.0):
            kern = 1 - abs(T_axis(spec, d, th, frac))
            lam = 4 * np.sin(frac * np.pi / 2) ** 2 / b["h"] ** 2          # -(5-point Laplacian) symbol along the axis
            visc = 1 - 1 / (1 + b["nu"] * b["dt"] * lam)
            rows.append({"theta": th, "kh_over_pi": frac, "kernel_loss": kern, "viscous_loss": visc, "ratio": kern / visc})
    out4[name] = {"params": {k: v for k, v in b.items() if k != "kernel"} | {"kernel": f"{kind} {cells} cells"},
                  "Re_h": (b["U"] * b["h"] / b["nu"]) if b["U"] else None, "rows": rows}
json.dump(out4, open('results/e4_budget.json', 'w'), indent=1)
for name, o in out4.items():
    r = [x for x in o["rows"] if x["theta"] == o["rows"][0]["theta"]]
    print(f"{name:17s} theta={r[0]['theta']:.3f} kernel/viscous loss at kh=pi/4..pi:", [f"{x['ratio']:.2g}" for x in r])

# ---------- E5: nugget limits (2-D, 3-D) and the refinement rule ----------
eps = 1e-8; out5 = {"eps": eps, "lim2d": [], "refine": {}}
for cells in (1.0, 1.5, 2.0, 3.0, 5.0, 9.9, 15.0, 20.0):
    n = 512 if cells > 10 else 256
    lg = lam_grid(gau(0.16, cells), n, 2); lm = lam_grid(mat(2.5, 0.16, cells), n, 2)
    out5["lim2d"].append({"ell_cells": cells, "gauss_share_below_eps": float(np.mean(lg < eps)),
                          "matern52_share_below_eps": float(np.mean(lm < eps)), "matern52_lam_min": float(lm.min()),
                          "matern52_cond": float(lm.max() / lm.min()) if lm.min() > 0 else None})
for cells in (9.9, 19.8):
    lm = lam_grid(mat(2.5, 0.16, cells), 512, 2)
    out5["refine"][str(cells)] = {"lam_min": float(lm.min()), "lam_max": float(lm.max()), "cond": float(lm.max()/lm.min()),
                                  "corner_loss_per_step": float(eps / (lm.min() + eps))}
r1, r2 = out5["refine"]["9.9"], out5["refine"]["19.8"]
out5["refine"]["cond_ratio"] = r2["cond"] / r1["cond"]
json.dump(out5, open('results/e5_nugget.json', 'w'), indent=1)
print("nugget: corner loss at 9.9 cells", round(r1["corner_loss_per_step"], 4), "-> at 19.8 cells (grid halved)", round(r2["corner_loss_per_step"], 3), "; cond ratio", round(out5["refine"]["cond_ratio"], 1))

# ---------- E6: what empirical Bayes / Kernel Flows pick for turbulent spectra (Chen-Owhadi-Stuart 2021, Thm 2.7) ----------
# Field ~ (-Lap)^(-s_f): |u_hat(k)|^2 ~ k^(-2 s_f). Energy spectrum E(k) ~ k^(-alpha) in d dims gives 2 s_f = alpha + d - 1.
# EB -> t = s_f; KF -> (s_f - d/2)/2 (admissible only if >= d/2, otherwise the selection sits at the lower end t ~ d/2).
cases = {"2-D velocity, E~k^-3": (2, 3.0), "2-D vorticity, E_omega~k^-1": (2, 1.0), "3-D velocity, E~k^-5/3": (3, 5/3)}
out6 = {}
for name, (d, alpha) in cases.items():
    s_f = (alpha + d - 1) / 2; t_eb = s_f; t_kf = (s_f - d/2) / 2
    out6[name] = {"d": d, "s_field": s_f, "t_EB": t_eb, "t_KF": t_kf, "KF_admissible": t_kf > d/2, "EB_admissible": t_eb > d/2,
                  "KSF_matern52_s": 2.5 + d/2, "EB_order": 2*t_eb, "KSF_order": 2*(2.5 + d/2)}
json.dump(out6, open('results/e6_selection.json', 'w'), indent=1)
for k, v in out6.items(): print(k, v)
