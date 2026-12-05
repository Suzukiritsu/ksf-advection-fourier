"""E8: the growth bound rho(A)^2 <= lambda_max(K(X,X)^{-1} K(Y,Y)) (proofs/symbol.md, Statement 5) against the measured
spectral radius, Taylor-Green cell, 32 x 32 grid, exact backtracking, no nugget. Writes results/e8_bound.json."""
import json, sys
import numpy as np
import scipy.linalg as sl
sys.path.insert(0, 'src'); from ksfstep import TWO_PI, departure_points, taylor_green, _blocked_matern

N = 32
h = TWO_PI / N
g = np.arange(N) * h
GX, GY = np.meshgrid(g, g, indexing="ij")
gx, gy = GX.ravel(), GY.ravel()


def gauss_ksf(ell):
    # KSF periodic Gaussian exp(-(1 - cos z)/ell^2) in each coordinate (ell in embedding units)
    return lambda ax, ay, bx, by: (np.exp(-(1 - np.cos(ax[:, None] - bx[None, :])) / ell**2)
                                   * np.exp(-(1 - np.cos(ay[:, None] - by[None, :])) / ell**2))


def matern(nu, ell):
    return lambda ax, ay, bx, by: _blocked_matern(nu, ell, ax, ay, bx, by)


kernels = [("gauss_ksf_0.955h", gauss_ksf(6.0 / N)), ("matern2.5_5h", matern(2.5, 5 * h))]
out = []
for name, kmat in kernels:
    Kxx = kmat(gx, gy, gx, gy)
    # sanity check: for Y = X shifted by a constant the bound is exactly 1
    sx, sy = gx + 0.37 * h, gy - 0.81 * h
    shift = float(sl.eigh(kmat(sx, sy, sx, sy), Kxx, eigvals_only=True).max())
    for cfl in (0.25, 0.5, 1.0, 2.0):
        xd, yd = departure_points(N, cfl * h, taylor_green)
        Kyx = kmat(xd, yd, gx, gy)
        Kyy = kmat(xd, yd, xd, yd)
        A = np.linalg.solve(Kxx, Kyx.T).T                  # K(Y,X) K(X,X)^{-1}; K(X,X) is symmetric
        rho = float(np.abs(np.linalg.eigvals(A)).max())
        lam = float(sl.eigh(Kyy, Kxx, eigvals_only=True).max())
        rec = dict(kernel=name, N=N, cfl=cfl, rho=rho, rho_sq=rho**2, bound=lam, holds=bool(rho**2 <= lam * (1 + 1e-12)),
                   shift_check=shift)
        out.append(rec)
        print(f"{name:18s} CFL {cfl:4}: rho = {rho:.5f}, rho^2 = {rho**2:.5f}, bound = {lam:.4f}, shift check = {shift:.8f}")
json.dump(out, open('results/e8_bound.json', 'w'), indent=1)
