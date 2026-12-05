"""E3b: the smallest viscous step that removes the growth. N = 32, Taylor-Green, CFL 0.5 / 1 / 2.
Bisection on s = nu*dt/h^2 with D = (I - nu dt Lap_h)^-1; critical grid Reynolds number Re_h* = U h / nu* = CFL / s*.
Writes results/e3_viscous.jsonl (one line per kernel and CFL)."""
import json, sys, numpy as np
sys.path.insert(0, 'src'); from ksfstep import *
from e3_growth import kernel_list, step_matrix
OUT = 'results/e3_viscous.jsonl'; N = 32; h = TWO_PI / N
done = set()
try:
    for line in open(OUT): done.add(json.loads(line)['key'])
except FileNotFoundError: pass
F = np.fft.fft(np.eye(N), axis=0); F2 = np.kron(F, F); F2inv = np.linalg.inv(F2)
k = TWO_PI * np.fft.fftfreq(N); lap = ((4*np.sin(k/2)**2)[:, None] + (4*np.sin(k/2)**2)[None, :]).ravel()
def D(s): return np.real(F2inv @ np.diag(1.0/(1 + s*lap)) @ F2)
for cfl in [float(c) for c in sys.argv[1].split(',')]:
    xd, yd = departure_points(N, cfl*h, taylor_green)
    for name, par in kernel_list(N):
        key = f"tg|N{N}|cfl{cfl}|{name}"
        if key in done: continue
        A = step_matrix(name, par, N, xd, yd)
        rho0 = spectral_radius(A)
        if rho0 <= 1 + 1e-9:
            rec = {"key": key, "kernel": name, "cfl": cfl, "rho0": rho0, "s_star": 0.0, "Re_h_star": None}
        else:
            lo, hi = 0.0, 0.05
            while spectral_radius(D(hi) @ A) > 1 + 1e-9: hi *= 2
            for _ in range(18):
                mid = (lo + hi) / 2
                if spectral_radius(D(mid) @ A) > 1 + 1e-9: lo = mid
                else: hi = mid
            rec = {"key": key, "kernel": name, "cfl": cfl, "rho0": rho0, "s_star": hi, "Re_h_star": cfl / hi}
        with open(OUT, 'a') as f: f.write(json.dumps(rec) + '\n')
        print(key, rec["rho0"], rec["s_star"], rec["Re_h_star"], flush=True)
print("E3b done")
