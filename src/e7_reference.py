"""Reference for E7: pseudo-spectral vorticity solver (2/3 dealiasing, RK4, exact viscous factor) on an M x M grid.

usage: python src/e7_reference.py M RHO NU [T]   -> results/e7_snapshots/reference_M{M}_rho{RHO}_nu{NU}.npy
"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from e7_shear import initial_vorticity, TWO_PI


def solve(Mg, rho, nu, T, cfl=0.25):
    k = np.fft.fftfreq(Mg, 1.0 / Mg)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    k2 = KX**2 + KY**2
    inv = np.where(k2 > 0, 1.0 / np.where(k2 > 0, k2, 1.0), 0.0)
    mask = (np.abs(KX) < Mg / 3) & (np.abs(KY) < Mg / 3)

    def rhs(wh):
        psi = wh * inv
        u = np.real(np.fft.ifft2(1j * KY * psi)); v = np.real(np.fft.ifft2(-1j * KX * psi))
        wx = np.real(np.fft.ifft2(1j * KX * wh)); wy = np.real(np.fft.ifft2(1j * KY * wh))
        return -np.fft.fft2(u * wx + v * wy) * mask

    wh = np.fft.fft2(initial_vorticity(Mg, rho)) * mask
    h = TWO_PI / Mg
    n = int(np.ceil(T / (cfl * h))); dt = T / n
    E = np.exp(-nu * k2 * dt / 2)                       # integrating factor for the viscous term (half step)
    for _ in range(n):
        a = rhs(wh)
        b = rhs(E * (wh + dt / 2 * a))
        c = rhs(E * wh + dt / 2 * b)
        d = rhs(E * E * wh + dt * E * c)
        wh = E * E * wh + dt / 6 * (E * E * a + 2 * E * (b + c) + d)
    return np.real(np.fft.ifft2(wh))


if __name__ == "__main__":
    Mg, rho, nu = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    T = float(sys.argv[4]) if len(sys.argv) > 4 else TWO_PI
    t0 = time.time()
    w = solve(Mg, rho, nu, T)
    os.makedirs("results/e7_snapshots", exist_ok=True)
    np.save(f"results/e7_snapshots/reference_M{Mg}_rho{int(rho)}_nu{nu:g}.npy", w.astype(np.float32))
    print("reference", Mg, rho, nu, "max|w|", float(np.abs(w).max()), round(time.time() - t0, 1), "s")
