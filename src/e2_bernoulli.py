"""E2: Theorem 3 (Bernoulli constants) against the aliasing sum, computed without cancellation:
1 - |T| = (1 - Re T) - (Im T)^2 / (|T| + Re T), with 1 - Re T = sum_{m != 0} w_m (1 - cos 2 pi m theta)."""
import json, numpy as np
from fractions import Fraction as F
# exact: C_s from Bernoulli polynomials equals the closed forms (rational coefficients)
B = {2: [F(1,6), F(-1), F(1)], 4: [F(-1,30), F(0), F(1), F(-2), F(1)], 6: [F(1,42), F(0), F(-1,2), F(0), F(5,2), F(-3), F(1)]}
def polyval(c, x): return sum(ci * x**i for i, ci in enumerate(c))
fact = {2: 2, 4: 24, 6: 720}
exact_ok = all(
    (-1)**(s+1) * (polyval(B[2*s], F(0)) - polyval(B[2*s], th)) / fact[2*s]
    == {1: th*(1-th)/2, 2: th**2*(1-th)**2/24, 3: th**2*(1-th)**2*(1+2*th*(1-th))/1440}[s]
    for s in (1, 2, 3) for th in [F(k, 97) for k in range(98)])
def C(s, th): return {1: th*(1-th)/2, 2: th**2*(1-th)**2/24, 3: th**2*(1-th)**2*(1+2*th*(1-th))/1440}[s]
def one_minus_absT(s, kappa_h, xi_h, th, M=4000):
    m = np.arange(-M, M+1); m = m[m != 0]
    r = ((kappa_h**2 + xi_h**2) / (kappa_h**2 + (xi_h + 2*np.pi*m)**2))**s    # c_m / c_0
    tot = 1 + r.sum(); w = r / tot
    one_minus_re = np.sum(w * (1 - np.cos(2*np.pi*m*th))); im = -np.sum(w * np.sin(2*np.pi*m*th))
    re = 1 - one_minus_re; absT = np.hypot(re, im)
    return one_minus_re - im**2 / (absT + re)
rows = []
for s, kappa_cells in [(1, None), (2, None), (3, None), (3, 9.9), (3, 5.4)]:
    for th in [0.1, 0.25, 0.5]:
        for xh in [0.4, 0.2, 0.1, 0.05]:
            kh = 0.0 if kappa_cells is None else np.sqrt(5.0)/kappa_cells      # Matern-5/2: kappa = sqrt(2 nu)/ell
            if s == 1 and kappa_cells is None:
                # flat-limit s = 1 is exactly linear interpolation; the m-sum (terms ~ 1/m^2) converges too slowly to truncate
                val = 1 - np.sqrt(1 - 2*th*(1 - th)*(1 - np.cos(xh)))
            else:
                val = one_minus_absT(s, kh, xh, th)
            pred = C(s, th) * (kh**2 + xh**2)**s
            rows.append({"s": s, "ell_cells": kappa_cells, "theta": th, "xi_h": xh, "one_minus_absT": val, "prediction": pred, "ratio": val/pred})
json.dump({"exact_polynomials_equal": exact_ok, "rows": rows}, open('results/e2_bernoulli.json', 'w'), indent=1)
print("exact Bernoulli = closed forms on 98 rational thetas:", exact_ok)
for s, lc in [(1, None), (3, None), (3, 9.9)]:
    rr = [r for r in rows if r["s"] == s and r["ell_cells"] == lc and r["theta"] == 0.25]
    print(f"s={s} ell={lc}: ratio at xi h = 0.4,0.2,0.1,0.05:", [round(r["ratio"], 5) for r in rr])
t = 0.5; xh = 2*np.pi/10
print("10-cell waves, theta 1/2: SF/KSF(1-D flat) damping ratio =", round(C(1, t)*xh**2 / (C(3, t)*xh**6)), "; exact sums:", round(one_minus_absT(1, 0, xh, t)/one_minus_absT(3, 0, xh, t)))
