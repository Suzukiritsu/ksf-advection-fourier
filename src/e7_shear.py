"""E7 (stretch): the double shear layer with the KSF advection step, in vorticity form on [0, 2pi)^2.

One time step follows KSF (eq. 2.7 backtracking, kernel interpolation of the velocity at the midpoints and of the
vorticity at the departure points), then an implicit viscous step with the 5-point Laplacian, as in the paper's
vorticity-form tests (App. B.1). Kernel interpolation is exact up to the aliasing truncation: the interpolant of grid
data is a trigonometric series, evaluated at the off-grid points by a type-2 non-uniform FFT (finufft).

usage: python src/e7_shear.py KERNEL N RHO NU CFL [T]
  KERNEL: bilinear | gauss_ksf | matern52_5h | matern32_5h
  RHO: layer sharpness of Minion & Brown (1997) on the unit square (30 thick, 80 thin); here mapped to [0, 2pi)
Writes one JSON line to results/e7_shear.jsonl and a snapshot of the final vorticity to results/e7_snapshots/.
"""
import json, os, sys, time
import numpy as np
import finufft
from scipy.special import ive

TWO_PI = 2 * np.pi


def make_interp(kernel, N, eps=1e-8, M=None):
    """Return interp(values on the N x N grid, x points, y points) -> values at the points."""
    h = TWO_PI / N
    if kernel == "bilinear":
        def interp(u, x, y):
            fx, fy = (x % TWO_PI) / h, (y % TWO_PI) / h
            i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
            tx, ty = fx - i0, fy - j0
            i1, j1 = (i0 + 1) % N, (j0 + 1) % N
            i0, j0 = i0 % N, j0 % N
            return ((1 - tx) * (1 - ty) * u[i0, j0] + tx * (1 - ty) * u[i1, j0]
                    + (1 - tx) * ty * u[i0, j1] + tx * ty * u[i1, j1])
        return interp
    M = M or (2 if kernel == "gauss_ksf" else 4)
    K = (2 * M + 1) * N
    k = np.arange(-K // 2, K // 2)                       # extended modes k + mN, CMCL order
    if kernel == "gauss_ksf":                            # eq. B.4 per coordinate, ell = 6/N, amplitude 1
        g = ive(np.abs(k), (N / 6.0) ** 2)
        c = g[:, None] * g[None, :]
    else:
        nu_k = 2.5 if kernel.startswith("matern52") else 1.5
        ell = 5 * h
        c = (2 * nu_k / ell**2 + (k[:, None] ** 2 + k[None, :] ** 2).astype(float)) ** (-(nu_k + 1.0))
    c = c / c.sum()                                      # kernel(0) = 1
    # alias sums S(k mod N) and the weights a = c / (S + eps / N^2)
    kb = (k + N // 2) % N                                # index of k mod N in 0..N-1 (order -N/2..N/2-1)
    S = c.reshape(2 * M + 1, N, 2 * M + 1, N).sum(axis=(0, 2))   # alias sums; row i of c has k mod N index i mod N
    a = c / (S[kb[:, None], kb[None, :]] + eps / N**2)

    def interp(u, x, y):
        uh = np.fft.fftshift(np.fft.fft2(u)) / N**2      # grid modes -N/2..N/2-1
        F = a * uh[kb[:, None], kb[None, :]]
        return np.real(finufft.nufft2d2(x, y, F.astype(np.complex128), eps=1e-12, isign=1))
    return interp


def velocity(w, N):
    k = np.fft.fftfreq(N, 1.0 / N)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    k2 = KX**2 + KY**2
    k2[0, 0] = 1.0
    psi = np.fft.fft2(w) / k2
    psi[0, 0] = 0.0
    return np.real(np.fft.ifft2(1j * KY * psi)), np.real(np.fft.ifft2(-1j * KX * psi))


def initial_vorticity(N, rho):
    """Minion & Brown's double shear layer, mapped from the unit square to [0, 2pi): rho -> rho / (2 pi)."""
    g = np.arange(N) * TWO_PI / N
    X, Y = np.meshgrid(g, g, indexing="ij")
    r = rho / TWO_PI
    # u = tanh(r (y - pi/2)) for y <= pi, tanh(r (3pi/2 - y)) for y > pi;  v = 0.05 sin x
    du_dy = np.where(Y <= np.pi, r / np.cosh(r * (Y - np.pi / 2)) ** 2, -r / np.cosh(r * (1.5 * np.pi - Y)) ** 2)
    dv_dx = 0.05 * np.cos(X)
    return dv_dx - du_dy


def run(kernel, N, rho, nu, cfl, T):
    h = TWO_PI / N
    g = np.arange(N) * h
    X, Y = [a.ravel() for a in np.meshgrid(g, g, indexing="ij")]
    interp = make_interp(kernel, N)
    w = initial_vorticity(N, rho)
    k = np.fft.fftfreq(N, 1.0 / N)
    lap = (4 * np.sin(k * h / 2) ** 2)[:, None] / h**2 + (4 * np.sin(k * h / 2) ** 2)[None, :] / h**2
    dt = cfl * h / 1.0                                   # max |u| = 1
    nsteps = int(round(T / dt))
    dt = T / nsteps
    w0max = np.abs(w).max()
    ens0 = float((w**2).sum())
    hist = []
    ens_hist = []
    for n in range(nsteps):
        u, v = velocity(w, N)
        xm, ym = X - 0.5 * dt * u.ravel(), Y - 0.5 * dt * v.ravel()
        um, vm = interp(u, xm, ym), interp(v, xm, ym)
        xd, yd = X - dt * um, Y - dt * vm
        w = interp(w, xd, yd).reshape(N, N)
        if nu > 0:
            w = np.real(np.fft.ifft2(np.fft.fft2(w) / (1 + nu * dt * lap)))
        if not np.isfinite(w).all() or np.abs(w).max() > 50 * w0max:
            hist.append((n + 1, float("inf")))
            break
        if (n + 1) % max(1, nsteps // 16) == 0:
            hist.append((n + 1, float(np.abs(w).max() / w0max)))
            ens_hist.append((n + 1, float((w**2).sum() / ens0)))
    wh = np.fft.fft2(w)
    kk = np.sqrt(np.fft.fftfreq(N, 1.0 / N)[:, None] ** 2 + np.fft.fftfreq(N, 1.0 / N)[None, :] ** 2)
    ens = np.abs(wh) ** 2
    top = float(ens[kk > N / 3].sum() / ens.sum()) if np.isfinite(ens).all() else float("nan")
    return w, {"kernel": kernel, "N": N, "rho": rho, "nu": nu, "cfl": cfl, "T": T, "steps": nsteps, "dt": dt,
               "maxw_ratio_history": hist, "maxw_ratio_final": hist[-1][1] if hist else None,
               "enstrophy_ratio_history": ens_hist, "initial_peak": float(w0max),
               "gridscale_enstrophy_share": top}


if __name__ == "__main__":
    kernel, N, rho, nu, cfl = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    T = float(sys.argv[6]) if len(sys.argv) > 6 else TWO_PI
    t0 = time.time()
    w, rec = run(kernel, N, rho, nu, cfl, T)
    rec["secs"] = round(time.time() - t0, 1)
    os.makedirs("results/e7_snapshots", exist_ok=True)
    long = T > 7.0
    tag = f"{kernel}_N{N}_rho{int(rho)}_nu{nu:g}_cfl{cfl:g}" + ("_T4pi" if long else "")
    np.save(f"results/e7_snapshots/{tag}.npy", w.astype(np.float32))
    with open("results/e7_shear_long.jsonl" if long else "results/e7_shear.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(tag, "maxw_final", rec["maxw_ratio_final"], "gridscale", round(rec["gridscale_enstrophy_share"], 5), rec["secs"], "s")
