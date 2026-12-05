"""E1: Theorem 1 (closed form of T with nugget) against a dense implementation, 1-D and 2-D."""
import json, sys, numpy as np
sys.path.insert(0, 'src'); from ksfstep import *
out = {"1d": [], "2d": []}
N = 64
def norm(fn):            # normalise so that kernel(0) = sum of all c = 1 (truncated at |k| <= 40N)
    tot = fn(np.arange(-40*N, 40*N+1)).sum(); return lambda k: fn(k)/tot
kers = {"gauss_ksf_0.955h": norm(lambda k: coeffs_gauss_ksf_1d(6.0/N, k)),
        "matern52_2h": norm(lambda k: coeffs_matern(2.5, 2*TWO_PI/N, np.asarray(k, float)**2, 1)),
        "matern52_9.9h": norm(lambda k: coeffs_matern(2.5, 9.9*TWO_PI/N, np.asarray(k, float)**2, 1))}
for name, fn in kers.items():
    for eps in [0.0, 1e-8, 1e-3]:
        for theta in [0.045, 0.25, 0.5, 0.8]:
            A = dense_step_1d(fn, N, theta*TWO_PI/N, eps)
            err = max(abs(transfer_1d(fn, N, k, theta, eps, M=39)*np.exp(-1j*k*theta*TWO_PI/N) - mode_response(A, N, k)) for k in range(-N//2, N//2))   # T is relative to the exact shift
            out["1d"].append({"kernel": name, "eps": eps, "theta": theta, "max_abs_diff": float(err)})
# 2-D: isotropic Matern-5/2, N = 16, l = 3 cells, coefficient set |k_i| <= M*N + N/2 used identically in both
N2, M = 16, 2; ell = 3*TWO_PI/N2; kmax = M*N2 + N2//2
kk = np.arange(-kmax, kmax+1); KX, KY = np.meshgrid(kk, kk, indexing='ij')
C = coeffs_matern(2.5, ell, (KX**2+KY**2).astype(float), 2); C = C/C.sum()
g = TWO_PI*np.arange(N2)/N2; X, Y = np.meshgrid(g, g, indexing='ij'); X, Y = X.ravel(), Y.ravel()
def kvals(d1, d2):
    E1 = np.exp(1j*np.multiply.outer(d1, kk)); E2 = np.exp(1j*np.multiply.outer(d2, kk))
    return np.real(np.sum(E1 * (E2 @ C.T), axis=1))          # sum_{a,b} E1[p,a] C[a,b] E2[p,b]
def cfn(kv):
    kv = np.asarray(kv); inside = (np.abs(kv[..., 0]) <= kmax) & (np.abs(kv[..., 1]) <= kmax)
    return np.where(inside, coeffs_matern(2.5, ell, (kv[..., 0]**2 + kv[..., 1]**2).astype(float), 2)/coeffs_matern(2.5, ell, (KX**2+KY**2).astype(float), 2).sum(), 0.0)
Kxx = kvals((X[:, None]-X[None, :]).ravel(), (Y[:, None]-Y[None, :]).ravel()).reshape(N2*N2, N2*N2)
for eps in [0.0, 1e-8]:
    for th in [(0.3, 0.7), (0.5, 0.5)]:
        sh = np.array(th)*TWO_PI/N2
        Kyx = kvals(((X-sh[0])[:, None]-X[None, :]).ravel(), ((Y-sh[1])[:, None]-Y[None, :]).ravel()).reshape(N2*N2, N2*N2)
        A = Kyx @ np.linalg.inv(Kxx + eps*np.eye(N2*N2)); err = 0.0
        for kx in range(-N2//2, N2//2):
            for ky in range(-N2//2, N2//2):
                v = np.exp(1j*(kx*X + ky*Y)); Td = (np.conj(v) @ (A @ v))/N2**2
                Tf = transfer_nd(cfn, N2, (kx, ky), th, eps, M=M+1)*np.exp(-1j*(kx*th[0] + ky*th[1])*TWO_PI/N2)
                err = max(err, abs(Td - Tf))
        out["2d"].append({"kernel": "matern52_iso_3h", "eps": eps, "theta": th, "max_abs_diff": float(err)})
json.dump(out, open('results/e1_closed_form.json', 'w'), indent=1)
print("1-D max diff by kernel:", {n: max(r["max_abs_diff"] for r in out["1d"] if r["kernel"] == n) for n in kers})
print("2-D max diffs:", [f'{r["max_abs_diff"]:.1e}' for r in out["2d"]])
