#!/usr/bin/env python3
"""Checker for PROBLEM.md, separate from the code in src/: every claim of Part C (C1-C5) and every number of Part D (D1-D6).

It uses only the definitions in PROBLEM.md (B1-B7) and checks the values recorded in results/.
It does not import or read anything in src/ or proofs/.

Run from the repository root (about 40 s on an M2 with two threads; peak memory about 230 MB):

    .venv/bin/python verify.py

Methods
  * exact rationals (fractions.Fraction): Bernoulli polynomials and C_1, C_2, C_3 (C3), the values of D5,
    the selection arithmetic of D6, the viscous number quoted in C5;
  * mpmath (34-50 significant digits): the 1-D step computed densely from physical-space kernel values,
    K(Y,X)(K(X,X)+eps I)^{-1}, against the closed form of C1, the posterior-variance identity C2 and the nugget
    identity C4; the asymptotics of C3 (the step summed exactly on the infinite grid, h -> 0);
  * float64: the same identities on a 2-D 8x8 grid; the Taylor-Green step matrices of B7 (D1-D3, C5), whose
    spectral radius is taken from LAPACK eigenvalues and, independently, from the Gelfand formula
    rho = lim ||A^n||^(1/n) with n = 2^24; the FFT eigenvalues of D4, checked against the aliasing sum of the
    Matern spectral density.
Every line printed is one check with PASS/FAIL and the numbers compared. The summary gives one line per claim
(C1-C5, D1-D6) and one for the supporting rows of results/e2_bernoulli.json, which no claim quotes; the last
line is ALL PASS or the list of failures.
"""
import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
import resource
import sys
import time
from fractions import Fraction as Fr
from math import comb, factorial
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy.linalg as sla

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
T0 = time.time()
STATUS = {}          # claim id -> list of bools
FAILED_LINES = []
CLAIMS = ("C1", "C2", "C3", "C4", "C5", "D1", "D2", "D3", "D4", "D5", "D6")
EXTRA = {"e2": "results/e2_bernoulli.json rows (supporting values for C3; not themselves a Part C/D claim)"}


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10          # bytes on macOS, KiB on Linux


def report(cid, ok, msg):
    ok = bool(ok)
    STATUS.setdefault(cid, []).append(ok)
    line = f"{'PASS' if ok else 'FAIL'}  {cid}: {msg}"
    if not ok:
        FAILED_LINES.append(line)
    print(line, flush=True)
    return ok


def section(title):
    print(f"\n== {title}  [t = {time.time() - T0:.0f} s, peak memory so far {peak_mb():.0f} MB]", flush=True)


def load_json(name):
    with open(RES / name) as f:
        return json.load(f)


def load_jsonl(name):
    out = {}
    with open(RES / name) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["key"]] = rec
    return out


def g(x, n=6):
    """Short string for an mpmath or float number."""
    if isinstance(x, (mp.mpf, mp.mpc)):
        return mp.nstr(x, n)
    return f"{x:.{n}g}"


# =============================================================================================
# 1. Exact rational arithmetic: Bernoulli polynomials, C_s, D5, D6, the numbers quoted in C5
# =============================================================================================

def bernoulli_numbers(n):
    B = [Fr(0)] * (n + 1)
    B[0] = Fr(1)
    for m in range(1, n + 1):
        B[m] = -sum(comb(m + 1, k) * B[k] for k in range(m)) / (m + 1)
    return B                                   # convention B_1 = -1/2


def bernoulli_poly(n):
    """Coefficients (index = power of x) of B_n(x) = sum_k C(n,k) B_k x^(n-k)."""
    B = bernoulli_numbers(n)
    return [comb(n, j) * B[n - j] for j in range(n + 1)]


def ptrim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def padd(p, q):
    n = max(len(p), len(q))
    return ptrim([(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)])


def pmul(p, q):
    out = [Fr(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return ptrim(out)


def pscale(p, c):
    return ptrim([c * a for a in p])


def peval(p, x):
    return sum(c * x ** i for i, c in enumerate(p))


def C_poly(s):
    """C_s(theta) = (-1)^(s+1) [B_2s(0) - B_2s(theta)] / (2s)!   (claim C3), as an exact polynomial."""
    Bp = bernoulli_poly(2 * s)
    diff = [-c for c in Bp]
    diff[0] += Bp[0]
    return pscale(diff, Fr((-1) ** (s + 1), factorial(2 * s)))


def part_exact():
    section("Exact rational arithmetic (C3 constants, D5, D6, numbers quoted in C5)")
    th = [Fr(0), Fr(1)]                       # the polynomial theta
    omt = [Fr(1), Fr(-1)]                     # 1 - theta
    B2 = bernoulli_poly(2)
    B6 = bernoulli_poly(6)
    B2_claim = [Fr(1, 6), Fr(-1), Fr(1)]
    B6_claim = [Fr(1, 42), Fr(0), Fr(-1, 2), Fr(0), Fr(5, 2), Fr(-3), Fr(1)]
    report("C3", B2 == B2_claim and B6 == B6_claim,
           f"Bernoulli polynomials from the recurrence: B_2 = {[str(c) for c in B2]}, "
           f"B_6 = {[str(c) for c in B6]} (coefficients of x^0..x^n) equal the forms in B6")
    C1 = C_poly(1)
    C2 = C_poly(2)
    C3 = C_poly(3)
    C1_claim = pscale(pmul(th, omt), Fr(1, 2))
    C3_claim = pscale(pmul(pmul(pmul(th, th), pmul(omt, omt)), padd([Fr(1)], pscale(pmul(th, omt), Fr(2)))),
                      Fr(1, 1440))
    C2_expected = pscale(pmul(pmul(th, th), pmul(omt, omt)), Fr(1, 24))
    report("C3", C1 == C1_claim,
           f"C_1 = (-1)^2 [B_2(0)-B_2(t)]/2! exact polynomial {[str(c) for c in C1]} == theta(1-theta)/2")
    report("C3", C3 == C3_claim,
           f"C_3 = (-1)^4 [B_6(0)-B_6(t)]/6! exact polynomial {[str(c) for c in C3]} == "
           f"theta^2(1-theta)^2(1+2theta(1-theta))/1440")
    report("C3", C2 == C2_expected,
           f"C_2 (not stated in PROBLEM.md, for completeness) = {[str(c) for c in C2]} == theta^2(1-theta)^2/24")
    pos = all(peval(C_poly(s), Fr(j, 200)) > 0 for s in (1, 2, 3) for j in range(1, 200))
    report("C3", pos, "C_1, C_2, C_3 > 0 at theta = j/200, j = 1..199 (exact), as 1-|T| >= 0 requires")

    c1h = peval(C1, Fr(1, 2))
    c3h = peval(C3, Fr(1, 2))
    report("D5", c1h == Fr(1, 8) and c3h == Fr(1, 15360),
           f"C_1(1/2) = {c1h} (claim 1/8), C_3(1/2) = {c3h} (claim 1/15360), exact")
    mp.mp.dps = 30
    xh = 2 * mp.pi / 10
    ratio = (mp.mpf(c1h.numerator) / c1h.denominator * xh ** 2) / (mp.mpf(c3h.numerator) / c3h.denominator * xh ** 6)
    closed = mp.mpf(1200000) / mp.pi ** 4
    report("D5", abs(ratio - 12319) <= 1 and abs(ratio - closed) < mp.mpf(10) ** -20,
           f"C_1(1/2)(xi h)^2 / (C_3(1/2)(xi h)^6) at xi h = 2pi/10 = 1920 (10/2pi)^4 = 1200000/pi^4 = "
           f"{mp.nstr(ratio, 10)}; claim 12,319 +- 1 (PROBLEM.md writes it C_1(xi h)^2/(C_3(xi h)^6))")

    # D6: s = (alpha + d - 1)/2, empirical Bayes t = s, Kernel Flows t = (s - d/2)/2
    e6 = load_json("e6_selection.json")
    rows = [((2, Fr(3)), Fr(2), Fr(1, 2), "2-D velocity, E~k^-3"),
            ((3, Fr(5, 3)), Fr(11, 6), Fr(1, 6), "3-D velocity, E~k^-5/3")]
    for (d, alpha), s_claim, kf_claim, key in rows:
        s = (alpha + d - 1) / 2
        kf = (s - Fr(d, 2)) / 2
        rec = e6[key]
        rec_ok = (abs(rec["s_field"] - float(s)) < 1e-12 and abs(rec["t_EB"] - float(s)) < 1e-12
                  and abs(rec["t_KF"] - float(kf)) < 1e-12)
        report("D6", s == s_claim and kf == kf_claim and rec_ok,
               f"(d, alpha) = ({d}, {alpha}): s = (alpha+d-1)/2 = {s} (claim {s_claim}), EB t = s = {s}, "
               f"KF t = (s-d/2)/2 = {kf} (claim {kf_claim}); results/e6 s={rec['s_field']}, "
               f"t_EB={rec['t_EB']}, t_KF={rec['t_KF']}")
    rec = e6["2-D vorticity, E_omega~k^-1"]
    s = (Fr(1) + 2 - 1) / 2
    kf = (s - 1) / 2
    report("D6", abs(rec["s_field"] - float(s)) < 1e-12 and abs(rec["t_KF"] - float(kf)) < 1e-12,
           f"extra row in results/e6 (2-D vorticity, alpha = 1): s = {s}, KF = {kf}; "
           f"record s={rec['s_field']}, t_KF={rec['t_KF']}")
    s_scope = {d: Fr(5, 2) + Fr(d, 2) for d in (1, 2, 3)}
    report("C3", s_scope[1] == 3 and s_scope[2] == Fr(7, 2) and s_scope[3] == 4
           and e6["2-D velocity, E~k^-3"]["KSF_matern52_s"] == 3.5
           and e6["3-D velocity, E~k^-5/3"]["KSF_matern52_s"] == 4.0,
           f"scope: Matern-5/2 has s = nu_K + d/2 = {s_scope[1]}, {s_scope[2]}, {s_scope[3]} in d = 1, 2, 3 "
           f"(claim: C_3 is the 1-D constant; s = 3.5 in 2-D and 4 in 3-D)")

    visc = Fr("0.002") * Fr("0.001") / Fr(4, 180) ** 2
    report("C5", visc == Fr("4.05e-3"),
           f"viscous number 0.002*0.001/(4/180)^2 = {visc} = {float(visc)} (claim 4.05e-3), exact")
    report("C5", Fr("0.04") * 150 == 6 and Fr("0.05") * 120 == 6,
           "the paper's Gaussian rule ell*N = 6: 0.04*150 = 6 and 0.05*120 = 6 (Tables 3, 4), exact; "
           "so ell = 6/N, physical width 6/(2pi) = 0.955 h")


# =============================================================================================
# 2. The constant C_s as a lattice sum (the identity behind C3), high precision
# =============================================================================================

def part_cs_series():
    section("C3: Bernoulli form of C_s equals the aliasing sum 2 sum_{m>=1} (1 - cos 2pi m theta)/(2pi m)^(2s)")
    mp.mp.dps = 40
    worst = mp.mpf(0)
    for s in (1, 2, 3):
        P = C_poly(s)
        for t in (Fr(9, 200), Fr(1, 10), Fr(1, 4), Fr(1, 3), Fr(1, 2), Fr(4, 5)):
            tm = mp.mpf(t.numerator) / t.denominator
            series = 2 * (mp.zeta(2 * s) - mp.re(mp.polylog(2 * s, mp.expj(2 * mp.pi * tm)))) / (2 * mp.pi) ** (2 * s)
            exact = peval(P, t)
            exactm = mp.mpf(exact.numerator) / exact.denominator
            worst = max(worst, abs(series / exactm - 1))
    report("C3", worst < mp.mpf(10) ** -30,
           f"s = 1, 2, 3; theta = 9/200, 1/10, 1/4, 1/3, 1/2, 4/5: max relative difference between "
           f"2(zeta(2s) - Re Li_2s(e^(2 pi i theta)))/(2pi)^(2s) and the exact C_s(theta) = {g(worst, 3)} (tol 1e-30)")


# =============================================================================================
# 3. 1-D: dense step vs closed form (C1), posterior variance (C2), nugget (C4), mpmath
# =============================================================================================

class Gauss1D:
    """KSF periodic Gaussian in 1-D (B2): exp(-(1 - cos(2 pi z / L))/ell^2); grid h = 1, L = N."""

    def __init__(self, N, ell_e):
        self.N = N
        self.L = mp.mpf(N)
        self.x = 1 / mp.mpf(ell_e) ** 2
        self.mmax = 64                       # far beyond where e^{-x} I_n(x) drops below the working precision
        self.name = f"KSF Gaussian 1-D, N={N}, ell={g(mp.mpf(ell_e), 4)} (=6/N, embedding)"

    def kern(self, z):
        return mp.exp(-(1 - mp.cos(2 * mp.pi * z / self.L)) * self.x)

    def coeffs(self, k):
        """{m: c(xi_k + 2 pi m/h)}, c(2 pi n/L) = e^{-x} I_n(x) (Jacobi-Anger); stop when negligible."""
        out = {0: mp.exp(-self.x) * mp.besseli(k, self.x)}
        tol = mp.mpf(10) ** (-mp.mp.dps - 12)
        for m in range(1, self.mmax + 1):
            cp = mp.exp(-self.x) * mp.besseli(k + m * self.N, self.x)
            cm = mp.exp(-self.x) * mp.besseli(k - m * self.N, self.x)
            out[m], out[-m] = cp, cm
            if cp + cm < tol * out[0] and m >= 2:
                return out
        raise RuntimeError("Gaussian Fourier coefficients did not become negligible")


class Matern1D:
    """Matern-5/2 (eq. B.6, sigma_K = 1) periodised by images; grid h = 1, L = N."""

    def __init__(self, N, ell, M=2000):
        self.N = N
        self.L = mp.mpf(N)
        self.a = mp.sqrt(5) / mp.mpf(ell)
        self.M = M
        self.mmax = M
        self.name = f"Matern-5/2 1-D periodised, N={N}, ell={ell}h"

    def k0(self, r):
        t = self.a * abs(r)
        return (1 + t + t * t / 3) * mp.exp(-t)

    def kern(self, z):
        L = self.L
        z = z - L * mp.floor(z / L + mp.mpf(1) / 2)
        tot = self.k0(z)
        tol = mp.mpf(10) ** (-mp.mp.dps - 6)
        n = 1
        while True:
            t = self.k0(z + n * L) + self.k0(z - n * L)
            tot += t
            if t < tol * tot:
                return tot
            n += 1

    def coeffs(self, k):
        """c(xi) = khat(xi)/L, khat(w) = (16/3) a^5/(a^2+w^2)^3 (1-D Fourier transform of B.6), |m| <= M.
        Terms decay like m^-6: the truncation changes T by < 1e-17."""
        a2 = self.a ** 2
        cst = mp.mpf(16) / 3 * self.a ** 5 / self.L
        w = 2 * mp.pi / self.L
        return {m: cst / (a2 + (w * (k + m * self.N)) ** 2) ** 3 for m in range(-self.M, self.M + 1)}


def zpowers(theta, M):
    z = mp.expj(-2 * mp.pi * theta)
    out = [mp.mpc(1)]
    for _ in range(M):
        out.append(out[-1] * z)
    return out


def closed_sums(cm, zp):
    num = mp.mpc(0)
    den = mp.mpf(0)
    for m, c in cm.items():
        den += c
        num += c * (zp[m] if m >= 0 else mp.conj(zp[-m]))
    return num, den


def circulant(vals, N):
    A = mp.matrix(N, N)
    for i in range(N):
        for j in range(N):
            A[i, j] = vals[(i - j) % N]
    return A


def run_1d(ker, shifts, epss):
    """Dense step S = K(Y,X)(K(X,X)+eps I)^{-1} from physical kernel values vs the closed form of C1.
    shifts: list of (p, theta) with a dt = (p + theta) h.  Returns worst-case statistics.
    The wavenumber loop is outermost so that only one wavenumber's Fourier coefficients are held at a time."""
    N = ker.N
    X = [mp.mpf(j) for j in range(N)]
    ks = list(range(-N // 2 + 1, N // 2 + 1))            # half-open zone, Nyquist once
    K = circulant([ker.kern(mp.mpf(d)) for d in range(N)], N)
    Kinv = {eps: mp.inverse(K + eps * mp.eye(N)) for eps in epss}
    S0 = {eps: K * Kinv[eps] for eps in epss if eps > 0}            # zero shift
    KY, S = {}, {}
    for (p, theta) in shifts:
        shift = p + mp.mpf(theta)
        KY[theta] = circulant([ker.kern(mp.mpf(d) - shift) for d in range(N)], N)   # K(Y,X), y_i = x_i - a dt
        for eps in epss:
            S[(eps, theta)] = KY[theta] * Kinv[eps]
    zps = {theta: zpowers(mp.mpf(theta), ker.mmax) for (p, theta) in shifts}
    st = dict(c1=mp.mpf(0), spread=mp.mpf(0), lam=mp.mpf(0), maxT=mp.mpf(0), eig_res=mp.mpf(0),
              c2_gp=mp.mpf(0), c2_b5=mp.mpf(0), c2_min=mp.mpf(1), c2_blp=mp.mpf(0),
              c4=mp.mpf(0), c4zero=mp.mpf(0), nT=0)
    for k in ks:
        cm = ker.coeffs(k)
        e = mp.matrix([mp.expj(2 * mp.pi * k * x / ker.L) for x in X])
        Ke = K * e
        lam = (e.H * Ke)[0, 0] / N
        lam_d = mp.re(lam)                                           # eigenvalue of K(X,X) at xi (Rayleigh quotient)
        st["eig_res"] = max(st["eig_res"], max(abs(Ke[j] - lam * e[j]) for j in range(N)) / abs(lam))
        st["lam"] = max(st["lam"], abs(lam_d / (N * sum(cm.values())) - 1))
        for eps, M0 in S0.items():                                   # C4 at zero shift
            Se = M0 * e
            want = lam_d / (lam_d + eps)
            st["c4zero"] = max(st["c4zero"], max(abs(Se[j] / e[j] - want) for j in range(N)))
        for (p, theta) in shifts:
            shift = p + mp.mpf(theta)
            zp = zps[theta]
            num, den = closed_sums(cm, zp)
            Td = {}
            for eps in epss:
                Se = S[(eps, theta)] * e
                Ts = [Se[j] / mp.expj(2 * mp.pi * k * (X[j] - shift) / ker.L) for j in range(N)]
                Td[eps] = Ts[0]
                st["spread"] = max(st["spread"], max(abs(t - Ts[0]) for t in Ts))
                Tc = num / (den + eps / N)                           # closed form of C1
                st["c1"] = max(st["c1"], abs(Ts[0] - Tc))
                st["maxT"] = max(st["maxT"], abs(Ts[0]), abs(Tc))
                st["nT"] += 1
            T0 = Td[epss[0]]
            for eps in epss[1:]:                                     # C4: T_eps = T_0 lam/(lam+eps)
                st["c4"] = max(st["c4"], abs(Td[eps] - T0 * lam_d / (lam_d + eps)))
            # C2 (a): B5 ratio sum_m c_m |e^{-2 pi i m theta} - T|^2 / sum_m c_m with T = the dense step (eps = 0)
            one_m = 1 - abs(T0) ** 2
            b5 = mp.mpf(0)
            for m, c in cm.items():
                zm = zp[m] if m >= 0 else mp.conj(zp[-m])
                b5 += c * abs(zm - T0) ** 2
            b5 /= den
            st["c2_b5"] = max(st["c2_b5"], abs(b5 / one_m - 1))
            st["c2_blp"] = max(st["c2_blp"], abs(num / den - T0))    # minimiser of E|V - tW|^2 over t
            # C2 (b): Gaussian-process posterior covariance of f(Y) given f(X), Rayleigh quotient at e_xi
            v = KY[theta].T * e                                      # K(X,Y) e
            eKe = mp.re((e.H * Ke)[0, 0])
            post = eKe - mp.re((v.H * (Kinv[epss[0]] * v))[0, 0])
            st["c2_gp"] = max(st["c2_gp"], abs((post / eKe) / one_m - 1))
            st["c2_min"] = min(st["c2_min"], one_m)
        del cm
    return st


def part_1d():
    section("C1, C2, C4 in 1-D: dense step from physical kernel values (mpmath, 34 digits) vs closed form")
    mp.mp.dps = 34
    shifts = [(1, "0.045"), (1, "0.25"), (-2, "0.5"), (0, "0.8")]
    epss = [mp.mpf(0), mp.mpf("1e-8"), mp.mpf("1e-3")]
    kernels = [Gauss1D(16, mp.mpf(6) / 16), Gauss1D(32, mp.mpf(6) / 32), Matern1D(16, 2), Matern1D(32, "9.9")]
    for ker in kernels:
        t0 = time.time()
        st = run_1d(ker, shifts, epss)
        tag = f"[{ker.name}; theta = 0.045, 0.25, 0.5, 0.8 with p = 1, 1, -2, 0; eps = 0, 1e-8, 1e-3; all {ker.N} wavenumbers]"
        report("C1", st["c1"] < 1e-15 and st["spread"] < 1e-25 and st["lam"] < 1e-15 and st["eig_res"] < 1e-25,
               f"{tag} max|T_dense - T_closed| = {g(st['c1'], 3)} (tol 1e-15) over {st['nT']} values; T_dense is the same at "
               f"every grid point to {g(st['spread'], 2)}; kernel-matrix eigenvalue at xi equals N sum_m c(xi+2pi m/h) to "
               f"rel {g(st['lam'], 2)}")
        report("C1", st["maxT"] <= 1 + mp.mpf(10) ** -25,
               f"{tag} max |T| = 1 - {g(1 - st['maxT'], 3)} <= 1")
        report("C2", st["c2_gp"] < 1e-12 and st["c2_b5"] < 1e-10 and st["c2_blp"] < 1e-15,
               f"{tag} eps = 0: 1-|T|^2 (from {g(st['c2_min'], 3)} up to 1) vs dense GP posterior variance ratio: "
               f"max rel diff {g(st['c2_gp'], 3)} (tol 1e-12); vs B5 sum E|V-TW|^2/E|V|^2: max rel diff "
               f"{g(st['c2_b5'], 3)} (tol 1e-10); best-linear-predictor coefficient = T to {g(st['c2_blp'], 3)}")
        report("C4", st["c4"] < 1e-25 and st["c4zero"] < 1e-25,
               f"{tag} max|T_eps - T_0 lam/(lam+eps)| = {g(st['c4'], 3)} (tol 1e-25); "
               f"zero shift: max|K(K+eps I)^-1 e_xi / e_xi - lam/(lam+eps)| = {g(st['c4zero'], 3)}  "
               f"({time.time() - t0:.1f} s)")


# =============================================================================================
# 4. 2-D (d = 2): the same identities in float64 on an 8x8 grid
# =============================================================================================

def part_2d():
    section("C1, C2, C4 in 2-D (d = 2): dense step on an 8x8 periodic grid (float64) vs closed form")
    N = 8
    L = float(N)                                       # h = 1
    idx = np.arange(N)
    I1, I2 = np.meshgrid(idx, idx, indexing="ij")
    P1 = I1.ravel().astype(float)
    P2 = I2.ravel().astype(float)

    def matern_iso(z1, z2, ell, nimg=9):
        z1 = (z1 + L / 2) % L - L / 2
        z2 = (z2 + L / 2) % L - L / 2
        out = np.zeros_like(z1)
        c = np.sqrt(5.0) / ell
        for n1 in range(-nimg, nimg + 1):
            for n2 in range(-nimg, nimg + 1):
                t = c * np.hypot(z1 + n1 * L, z2 + n2 * L)
                out += (1 + t + t * t / 3) * np.exp(-t)
        return out

    def matern_c(w1, w2, ell):      # c(xi) = khat(xi)/L^2, 2-D transform 10 pi 5^(5/2) ell^-5 (5/ell^2+|w|^2)^(-7/2)
        return 10 * np.pi * 5 ** 2.5 / ell ** 5 * (5 / ell ** 2 + w1 ** 2 + w2 ** 2) ** (-3.5) / L ** 2

    ell_e = 6.0 / N
    xg = 1 / ell_e ** 2
    mp.mp.dps = 30
    # 1-D Fourier coefficients e^{-x} I_n(x) of exp(-(1-cos)/ell^2); the 2-D product kernel has c = c1(k1) c1(k2)
    gauss_c1 = {n: float(mp.exp(-mp.mpf(xg)) * mp.besseli(n, mp.mpf(xg))) for n in range(-60, 61)}

    def gauss_coef(orders):
        return np.array([gauss_c1[int(n)] for n in orders])

    def gauss_prod(z1, z2):
        return np.exp(-((1 - np.cos(2 * np.pi * z1 / L)) + (1 - np.cos(2 * np.pi * z2 / L))) * xg)

    kers = [("isotropic Matern-5/2 periodised, ell = 3h", lambda z1, z2: matern_iso(z1, z2, 3.0), 150),
            ("KSF Gaussian product, ell = 6/N", gauss_prod, 6)]
    shifts = [((1, -2), (0.3, 0.7)), ((0, 0), (0.5, 0.5)), ((2, 0), (0.045, 0.8))]
    epss = [0.0, 1e-8, 1e-3]
    ks = list(range(-N // 2 + 1, N // 2 + 1))
    D1 = P1[:, None] - P1[None, :]
    D2 = P2[:, None] - P2[None, :]
    for name, kern, M in kers:
        K = kern(D1, D2)
        m = np.arange(-M, M + 1)
        worst = dict(c1=0.0, spread=0.0, lam=0.0, maxT=0.0, c2=0.0, c2gp=0.0, c4=0.0, c4z=0.0)
        Kinv = {eps: np.linalg.inv(K + eps * np.eye(N * N)) for eps in epss}
        KY = {}
        S = {}
        for (p, th) in shifts:
            sh = (p[0] + th[0], p[1] + th[1])
            KY[p] = kern(D1 - sh[0], D2 - sh[1])                 # K(Y,X), y_i = x_i - a dt
            for eps in epss:
                S[(eps, p)] = KY[p] @ Kinv[eps]
        for k1 in ks:
            for k2 in ks:
                e = np.exp(2j * np.pi * (k1 * P1 + k2 * P2) / L)
                eKe = np.real(np.vdot(e, K @ e))
                lam = eKe / N ** 2                               # eigenvalue of K(X,X) at xi (Rayleigh quotient)
                for eps in epss[1:]:
                    S0e = K @ (Kinv[eps] @ e)
                    worst["c4z"] = max(worst["c4z"], np.max(np.abs(S0e / e - lam / (lam + eps))))
                if name.startswith("isotropic"):
                    w1 = 2 * np.pi * (k1 + m * N) / L
                    w2 = 2 * np.pi * (k2 + m * N) / L
                    C = matern_c(w1[:, None], w2[None, :], 3.0)
                else:
                    C = np.outer(gauss_coef(k1 + m * N), gauss_coef(k2 + m * N))
                den = C.sum()
                worst["lam"] = max(worst["lam"], abs(lam / (N ** 2 * den) - 1))
                for (p, th) in shifts:
                    sh = (p[0] + th[0], p[1] + th[1])
                    z1 = np.exp(-2j * np.pi * m * th[0])
                    z2 = np.exp(-2j * np.pi * m * th[1])
                    num = z1 @ C @ z2
                    eshift = np.exp(2j * np.pi * (k1 * (P1 - sh[0]) + k2 * (P2 - sh[1])) / L)
                    Td = {}
                    for eps in epss:
                        Ts = (S[(eps, p)] @ e) / eshift
                        T = Ts[0]
                        Td[eps] = T
                        worst["spread"] = max(worst["spread"], np.max(np.abs(Ts - T)))
                        Tc = num / (den + eps / N ** 2)
                        worst["c1"] = max(worst["c1"], abs(T - Tc))
                        worst["maxT"] = max(worst["maxT"], abs(T), abs(Tc))
                    T0 = Td[0.0]
                    for eps in epss[1:]:
                        worst["c4"] = max(worst["c4"], abs(Td[eps] - T0 * lam / (lam + eps)))
                    b5 = np.sum(C * np.abs(np.outer(z1, z2) - T0) ** 2) / den
                    worst["c2"] = max(worst["c2"], abs(b5 - (1 - abs(T0) ** 2)))
                    v = KY[p].T @ e
                    q = (eKe - np.real(np.vdot(v, Kinv[0.0] @ v))) / eKe
                    worst["c2gp"] = max(worst["c2gp"], abs(q - (1 - abs(T0) ** 2)))
        tag = f"[2-D {name}; theta = (0.3,0.7), (0.5,0.5), (0.045,0.8); eps = 0, 1e-8, 1e-3; all 64 wavenumbers]"
        report("C1", worst["c1"] < 1e-9 and worst["spread"] < 1e-9 and worst["lam"] < 1e-9 and worst["maxT"] <= 1 + 1e-9,
               f"{tag} max|T_dense - T_closed| = {worst['c1']:.2e} (float64, tol 1e-9; m-sums |m_i| <= {M}); "
               f"spread over grid points {worst['spread']:.1e}; eigenvalue = N^2 sum_m c_m to rel {worst['lam']:.1e}; "
               f"max|T| = {worst['maxT']:.12f}")
        report("C2", worst["c2"] < 1e-9 and worst["c2gp"] < 1e-9,
               f"{tag} eps = 0: |B5 ratio - (1-|T|^2)| <= {worst['c2']:.1e}, |GP posterior ratio - (1-|T|^2)| <= "
               f"{worst['c2gp']:.1e} (absolute, tol 1e-9)")
        report("C4", worst["c4"] < 1e-9 and worst["c4z"] < 1e-9,
               f"{tag} max|T_eps - T_0 lam/(lam+eps)| = {worst['c4']:.1e}; zero shift max|S e/e - lam/(lam+eps)| = "
               f"{worst['c4z']:.1e} (tol 1e-9)")


# =============================================================================================
# 5. C3 asymptotics: the step summed exactly on the infinite grid, h -> 0
# =============================================================================================

PCOEF = {1: [1], 2: [1, 1], 3: [1, 1, Fr(1, 3)]}    # Matern kernel = P(kappa r) exp(-kappa r), s = nu_K + 1/2


def _S_sum(s, beta, u, q):
    """sum_{m>=0} P(beta (m+u)) q^m in closed form (sum_m m^i q^m for i = 0, 1, 2)."""
    G = [1 / (1 - q), q / (1 - q) ** 2, q * (1 + q) / (1 - q) ** 3]
    tot = mp.mpc(0)
    for j, pj in enumerate(PCOEF[s]):
        pj = mp.mpf(pj.numerator) / pj.denominator if isinstance(pj, Fr) else mp.mpf(pj)
        for i in range(j + 1):
            tot += pj * beta ** j * comb(j, i) * (u ** (j - i) if j > i else 1) * G[i]
    return tot


def T_inf(s, beta, phi, theta):
    """T(xi) of B4 for the 1-D Matern with s = nu_K + 1/2 on the infinite grid (h = 1, beta = kappa_M h,
    phi = xi h, a dt = (p + theta) h, eps = 0):
      T = e^{i phi theta} sum_n k((n - theta)h) e^{-i phi n} / sum_n k(n h) e^{-i phi n},
    each sum split into n >= 1 and n <= 0 and summed exactly as geometric series."""
    q1 = mp.exp(-beta - 1j * phi)
    q2 = mp.exp(-beta + 1j * phi)
    num = mp.exp(beta * theta) * q1 * _S_sum(s, beta, 1 - theta, q1) + mp.exp(-beta * theta) * _S_sum(s, beta, theta, q2)
    den = _S_sum(s, beta, mp.mpf(0), q1) + _S_sum(s, beta, mp.mpf(0), q2) - 1
    return mp.expj(phi * theta) * num / den


def T_brute(s, beta, phi, theta, M=800):
    def kap(r):
        t = beta * abs(r)
        return sum((mp.mpf(c.numerator) / c.denominator if isinstance(c, Fr) else c) * t ** j
                   for j, c in enumerate(PCOEF[s])) * mp.exp(-t)
    num = mp.fsum(kap(n - theta) * mp.expj(-phi * n) for n in range(-M, M + 1))
    den = mp.fsum(kap(n) * mp.expj(-phi * n) for n in range(-M, M + 1))
    return mp.expj(phi * theta) * num / den


def T_fourier(s, beta, phi, theta, M=3000):
    """Closed form of C1 with c(xi) proportional to (kappa_M^2 + xi^2)^(-s), |m| <= M."""
    zp = zpowers(theta, M)
    cm = {m: (beta ** 2 + (phi + 2 * mp.pi * m) ** 2) ** (-s) for m in range(-M, M + 1)}
    num, den = closed_sums(cm, zp)
    return num / den


def part_c3():
    section("C3: 1 - |T| / (C_s(theta) (h^2(kappa_M^2 + xi^2))^s) -> 1 as h -> 0 (1-D Matern, s = 1, 2, 3; mpmath 50 digits)")
    mp.mp.dps = 50
    b, ph, th = mp.mpf("0.3"), mp.mpf("0.7"), mp.mpf("0.25")
    d_brute = max(abs(T_inf(s, b, ph, th) - T_brute(s, b, ph, th)) for s in (1, 2, 3))
    d_four = abs(T_inf(3, b, ph, th) - T_fourier(3, b, ph, th))
    report("C3", d_brute < mp.mpf(10) ** -40 and d_four < mp.mpf(10) ** -18,
           f"exact infinite-grid sums vs brute-force physical sums (|n| <= 800) at kappa h = 0.3, xi h = 0.7, "
           f"theta = 1/4: max diff {g(d_brute, 3)} (s = 1, 2, 3); vs the Fourier closed form of C1 (|m| <= 3000), "
           f"s = 3: {g(d_four, 3)}")
    for s in (1, 2, 3):
        Cp = C_poly(s)
        worst_last = mp.mpf(0)
        facs = []
        coef_drift = mp.mpf(0)
        lines = []
        for theta in (Fr(1, 10), Fr(1, 4), Fr(1, 2), Fr(4, 5)):
            tm = mp.mpf(theta.numerator) / theta.denominator
            c = peval(Cp, theta)
            cm = mp.mpf(c.numerator) / c.denominator
            for (kap, xi) in ((1, 1), (1, 3)):
                ratios, hs = [], []
                for k in range(0, 9):
                    h = mp.mpf("0.4") / 2 ** k
                    T = T_inf(s, kap * h, xi * h, tm)
                    ratios.append((1 - abs(T)) / (cm * (h * h * (kap ** 2 + xi ** 2)) ** s))
                    hs.append(h * h * (kap ** 2 + xi ** 2))
                errs = [r - 1 for r in ratios]
                facs += [errs[i] / errs[i + 1] for i in range(5, 8)]
                worst_last = max(worst_last, abs(errs[-1]))
                # the O(h^2) term: (ratio - 1)/(h^2(kappa^2+xi^2)) must settle to a constant
                c7, c8 = errs[-2] / hs[-2], errs[-1] / hs[-1]
                coef_drift = max(coef_drift, abs(c8 / c7 - 1))
                if theta == Fr(1, 4):
                    lines.append(f"kappa={kap}, xi={xi}: " + ", ".join(mp.nstr(r, 7) for r in ratios[::2]))
        okf = all(3.9 < f < 4.1 for f in facs)
        report("C3", worst_last < 1e-4 and okf and coef_drift < 0.01,
               f"s = {s} (nu_K = {s - 0.5}): ratio at h = 0.4*2^-k, k = 0,2,4,6,8 (theta = 1/4) "
               f"[{'; '.join(lines)}]; over theta = 1/10, 1/4, 1/2, 4/5 and (kappa, xi) = (1,1), (1,3): "
               f"max|ratio - 1| at h = 0.4/256 is {g(worst_last, 3)}; |ratio - 1| shrinks by "
               f"{g(min(facs), 4)}..{g(max(facs), 4)} per halving of h (O(h^2) gives 4; tol 3.9..4.1) and "
               f"(ratio - 1)/(h^2(kappa^2+xi^2)) changes by at most {g(coef_drift, 2)} between the last two h (tol 1%)")


def part_e2():
    section("results/e2_bernoulli.json rows (supporting values for C3, not a Part C/D claim), recomputed")
    mp.mp.dps = 40
    e2 = load_json("e2_bernoulli.json")
    groups = {}             # label -> [max rel diff of 1-|T|, max rel diff of prediction, rows]
    lin_check = mp.mpf(0)
    for r in e2["rows"]:
        s, th, xh, ell = r["s"], Fr(str(r["theta"])), mp.mpf(str(r["xi_h"])), r["ell_cells"]
        tm = mp.mpf(th.numerator) / th.denominator
        if ell is None:
            # kappa_M = 0: c_m proportional to |m + x|^(-2s), x = xi h/(2 pi); group m by residue mod q (theta = p/q)
            # and sum each class exactly with Hurwitz zeta functions
            x = xh / (2 * mp.pi)
            q = th.denominator
            num = mp.mpc(0)
            for rr in range(q):
                y = (rr + x) / q
                num += mp.expj(-2 * mp.pi * rr * tm) * mp.mpf(q) ** (-2 * s) * (mp.zeta(2 * s, y) + mp.zeta(2 * s, 1 - y))
            den = mp.zeta(2 * s, x) + mp.zeta(2 * s, 1 - x)
            T = num / den
            kh2 = 0
            if s == 1:
                # c ~ xi^-2 is linear interpolation: T = e^{i xi h theta}((1 - theta) + theta e^{-i xi h}), so
                # 1 - |T| = 1 - sqrt(1 - 2 theta(1-theta)(1 - cos xi h)) exactly
                lin = 1 - mp.sqrt(1 - 2 * tm * (1 - tm) * (1 - mp.cos(xh)))
                lin_check = max(lin_check, abs((1 - abs(T)) / lin - 1))
            label = f"s = {s}, kappa_M = 0"
        else:
            beta = mp.sqrt(2 * s - 1) / mp.mpf(str(ell))        # kappa_M h = sqrt(2 nu_K)/ell, nu_K = s - 1/2
            T = T_inf(s, beta, xh, tm)
            kh2 = beta ** 2
            label = f"s = {s}, ell = {ell} h"
        val = 1 - abs(T)
        c = peval(C_poly(s), th)
        pred = mp.mpf(c.numerator) / c.denominator * (kh2 + xh ** 2) ** s
        gr = groups.setdefault(label, [0.0, 0.0, 0])
        gr[0] = max(gr[0], float(abs(r["one_minus_absT"] / val - 1)))
        gr[1] = max(gr[1], float(abs(pred / r["prediction"] - 1)))
        gr[2] += 1
    report("e2", lin_check < mp.mpf(10) ** -30,
           f"for s = 1, kappa_M = 0 the aliasing sums give exactly linear interpolation's 1 - |T| = "
           f"1 - sqrt(1 - 2 theta(1-theta)(1 - cos xi h)) (max rel diff {g(lin_check, 3)}), as C3's "
           f"'C_1 = theta(1-theta)/2 (linear interpolation)' says")
    for label, (dv, dp, n) in groups.items():
        report("e2", dv < 1e-8 and dp < 1e-12,
               f"{label} ({n} rows): recorded 1-|T| vs exact, max rel diff {dv:.2e} (tol 1e-8); recorded prediction "
               f"C_s(theta)(h^2(kappa^2+xi^2))^s vs exact, max rel diff {dp:.1e}"
               + (" -- the recorded values are too small, by about 2/(M (2 pi)^2 C_1(theta)) relative, as from "
                  "summing |m| <= M with M near 4000 and no tail; the recorded 'ratio' column for s = 1 is off by "
                  "as much" if dv >= 1e-8 and label.startswith("s = 1") else ""))


# =============================================================================================
# 6. Taylor-Green step matrices (B7): D1, D2, D3, C5
# =============================================================================================

TWO_PI = 2 * np.pi


def tg_departure(N, dt, nsub=200):
    """Grid points X (index i*N + j for x_i, y_j) and departure points Y: dz/dt = u integrated backwards
    over dt with classical RK4, nsub substeps."""
    h = TWO_PI / N
    gr = np.arange(N) * h
    A1, A2 = np.meshgrid(gr, gr, indexing="ij")
    X1, X2 = A1.ravel(), A2.ravel()
    x, y = X1.copy(), X2.copy()
    tau = dt / nsub

    def mu(x, y):                                     # minus the velocity
        return -np.sin(x) * np.cos(y), np.cos(x) * np.sin(y)
    for _ in range(nsub):
        k1 = mu(x, y)
        k2 = mu(x + 0.5 * tau * k1[0], y + 0.5 * tau * k1[1])
        k3 = mu(x + 0.5 * tau * k2[0], y + 0.5 * tau * k2[1])
        k4 = mu(x + tau * k3[0], y + tau * k3[1])
        x = x + tau / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y = y + tau / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return X1, X2, x, y


def gauss_ksf_2d(Y1, Y2, N, ell):
    """K(Y, X) for G = exp(-|Phi(x)-Phi(y)|^2/(2 ell^2)) (B.3-B.4) on [0,2pi)^2: product over coordinates
    of exp(-(1 - cos(dz))/ell^2)."""
    gr = np.arange(N) * (TWO_PI / N)
    G1 = np.exp(-(1 - np.cos(Y1[:, None] - gr[None, :])) / ell ** 2)
    G2 = np.exp(-(1 - np.cos(Y2[:, None] - gr[None, :])) / ell ** 2)
    return (G1[:, :, None] * G2[:, None, :]).reshape(Y1.size, N * N)


def matern52_2d(Y1, Y2, X1, X2, ell, nimg=3, block=128):
    """Isotropic Matern-5/2 (B.6, sigma_K = 1) periodised on [0,2pi)^2 by summing images |n_i| <= nimg
    (omitted images are farther than 7 pi: their sum is below 1e-17), built in row blocks."""
    out = np.empty((Y1.size, X1.size))
    c = np.sqrt(5.0) / ell
    for b0 in range(0, Y1.size, block):
        b1 = min(Y1.size, b0 + block)
        d1 = (Y1[b0:b1, None] - X1[None, :] + np.pi) % TWO_PI - np.pi
        d2 = (Y2[b0:b1, None] - X2[None, :] + np.pi) % TWO_PI - np.pi
        acc = np.zeros_like(d1)
        for n1 in range(-nimg, nimg + 1):
            for n2 in range(-nimg, nimg + 1):
                t = c * np.hypot(d1 + TWO_PI * n1, d2 + TWO_PI * n2)
                acc += (1 + t + t * t / 3) * np.exp(-t)
        out[b0:b1] = acc
    return out


def bilinear_T(Y1, Y2, N):
    """Transpose of the bilinear-interpolation step matrix on the periodic grid."""
    h = TWO_PI / N
    u1, u2 = Y1 / h, Y2 / h
    i0, j0 = np.floor(u1).astype(int), np.floor(u2).astype(int)
    f1, f2 = u1 - i0, u2 - j0
    A = np.zeros((N * N, N * N))
    rows = np.arange(N * N)
    for di, wi in ((0, 1 - f1), (1, f1)):
        for dj, wj in ((0, 1 - f2), (1, f2)):
            np.add.at(A, (rows, ((i0 + di) % N) * N + (j0 + dj) % N), wi * wj)
    return np.ascontiguousarray(A.T)


def step_T(KYX, KXX):
    """A^T = K(X,X)^{-1} K(Y,X)^T for A = K(Y,X) K(X,X)^{-1} (no nugget), by Cholesky (K(X,X) is symmetric
    positive definite; its transpose is Fortran-ordered and is factored in place). A^T has the spectrum of A."""
    c = sla.cho_factor(KXX.T, overwrite_a=True, check_finite=False)
    return sla.cho_solve(c, KYX.T, overwrite_b=True, check_finite=False)


def rho_eig(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def max_row_sum_A(AT, chunk=256):
    """max_i sum_j |A_ij| (the infinity norm of A), from A^T in column chunks."""
    return max(float(np.max(np.sum(np.abs(AT[:, j:j + chunk]), axis=0))) for j in range(0, AT.shape[1], chunk))


def rho_gelfand(M, k=24, consume=False):
    """Gelfand formula: rho = lim ||M^n||^(1/n); ||M^n||^(1/n) >= rho for every n (upper bound) and its error
    is about log(C)/n, so one Richardson step 2 log g(2^k) - log g(2^(k-1)) removes it.
    consume=True overwrites M (saves one copy)."""
    B = M if consume else M.copy()
    c = np.linalg.norm(B)
    B /= c
    logs = np.log(c)
    vals = []
    for j in range(1, k + 1):
        B = B @ B
        c = np.linalg.norm(B)
        B /= c
        logs = 2 * logs + np.log(c)
        vals.append(logs / 2 ** j)
    return float(np.exp(vals[-1])), float(np.exp(2 * vals[-1] - vals[-2]))


def visc_matrix(s, N):
    """Dense D(s) = (I - s Lap~)^(-1), Lap~ the periodic 5-point Laplacian in grid units on the N x N grid
    (grid point index i*N + j). (I - s Lap~) is block-circulant with eigenvalues 1 + s(4 sin^2(pi k1/N) +
    4 sin^2(pi k2/N)), so D[(i1,j1),(i2,j2)] = d[(i1-i2) mod N, (j1-j2) mod N] with d = ifft2(1/(1 + s mu))."""
    kk = np.arange(N)
    m1 = 4 * np.sin(np.pi * kk / N) ** 2
    d = np.real(np.fft.ifft2(1.0 / (1 + s * (m1[:, None] + m1[None, :]))))
    di = (kk[:, None] - kk[None, :]) % N
    return d[di[:, None, :, None], di[None, :, None, :]].reshape(N * N, N * N)


def apply_I_minus_sLap(w, s, N):
    """(I - s Lap~) w with the 5-point stencil, for checking visc_matrix."""
    W = w.reshape(N, N)
    lap = np.roll(W, 1, 0) + np.roll(W, -1, 0) + np.roll(W, 1, 1) + np.roll(W, -1, 1) - 4 * W
    return (W - s * lap).ravel()


def visc(AT, s, N):
    """D(s) A for A = (A^T)^T (same spectrum as A^T D(s))."""
    return visc_matrix(s, N) @ AT.T


def build_AT(kind, N, cfl):
    h = TWO_PI / N
    X1, X2, Y1, Y2 = tg_departure(N, cfl * h)        # max|u| = 1, so dt = CFL h / max|u| = CFL h
    if kind == "bilinear":
        return bilinear_T(Y1, Y2, N)
    if kind == "gauss":
        ell = 6.0 / N
        KXX = gauss_ksf_2d(X1, X2, N, ell)
        KYX = gauss_ksf_2d(Y1, Y2, N, ell)
    else:
        ell = 5 * h
        KXX = matern52_2d(X1, X2, X1, X2, ell)
        KYX = matern52_2d(Y1, Y2, X1, X2, ell)
    return step_T(KYX, KXX)


def part_tg():
    e3 = load_jsonl("e3_growth.jsonl")
    e3v = load_jsonl("e3_viscous.jsonl")
    # D2's N = 40 matrix (1600 x 1600) is the largest: compute it first, so that the memory it frees is reused
    # by the smaller N = 32 matrices below; its result is printed in the D2 section
    d2 = {}
    for N2 in (40, 24):
        t0 = time.time()
        AT = build_AT("gauss", N2, 1.0)
        rs = max_row_sum_A(AT)
        r_e = rho_eig(AT)
        g_up, g_ex = rho_gelfand(AT, consume=True)
        d2[N2] = (r_e, g_up, g_ex, rs, time.time() - t0)
        del AT

    section("Taylor-Green cell (B7): departure points")
    N = 32
    h = TWO_PI / N
    # |u|^2 = a + b - 2ab with a = sin^2 x, b = sin^2 y in [0,1]: bilinear, so its maximum 1 is at a corner
    a = np.linspace(0, TWO_PI, 401)
    A1, A2 = np.meshgrid(a, a, indexing="ij")
    umax = float(np.max(np.hypot(np.sin(A1) * np.cos(A2), np.cos(A1) * np.sin(A2))))
    del A1, A2
    X1, X2, Y1, Y2 = tg_departure(N, 2 * h, 200)
    _, _, Z1, Z2 = tg_departure(N, 2 * h, 400)
    dpsi = float(np.max(np.abs(np.sin(Y1) * np.sin(Y2) - np.sin(X1) * np.sin(X2))))
    dsub = float(np.max(np.hypot(Y1 - Z1, Y2 - Z2)))
    report("D1", abs(umax - 1) < 1e-12 and dpsi < 1e-12 and dsub < 1e-12,
           f"max|u| on a 401^2 sample = {umax:.15f} (so dt = CFL h); RK4 departure points at CFL 2: stream "
           f"function sin x sin y conserved to {dpsi:.1e}, 200 vs 400 substeps differ by {dsub:.1e}")

    section("D1 / C5: spectral radius of the step matrix, N = 32 (eigenvalues; Gelfand formula as second method)")
    keep = {}
    cases = [("bilinear", 1.0, "tg|N32|cfl1.0|bilinear", 1.0, 1e-9, "D1"),
             ("gauss", 1.0, "tg|N32|cfl1.0|gauss_ksf_0.955h", 1.00395, 2e-5, "D1"),
             ("matern", 1.0, "tg|N32|cfl1.0|matern2.5_5h", 1.00207, 2e-5, "D1"),
             ("gauss", 2.0, "tg|N32|cfl2.0|gauss_ksf_0.955h", 1.00778, 2e-5, "D1"),
             ("gauss", 0.5, "tg|N32|cfl0.5|gauss_ksf_0.955h", None, None, "C5")]
    for kind, cfl, key, claim, tol, cid in cases:
        t0 = time.time()
        AT = build_AT(kind, N, cfl)
        rs = max_row_sum_A(AT)                               # max row sum of |A|
        r_e = rho_eig(AT)
        g_up, g_ex = rho_gelfand(AT, consume=(kind != "gauss"))   # the Gaussian matrices are kept for C5/D3
        rec = e3[key]
        label = {"bilinear": "bilinear", "gauss": "KSF Gaussian ell = 6/N", "matern": "Matern-5/2 ell = 5h"}[kind]
        nums = (f"rho_eig = {r_e:.10f}, Gelfand ||A^n||^(1/n) n=2^24: {g_up:.10f} (upper bound), "
                f"extrapolated {g_ex:.10f}; record {rec['rho']:.10f}; max row sum |A| {rs:.8f} "
                f"(record {rec['rowsum_abs_max']:.8f}) ({time.time() - t0:.1f} s)")
        methods_ok = abs(r_e - g_ex) < 1e-6 and g_up >= r_e - 1e-12
        rec_ok = abs(r_e - rec["rho"]) < (tol if tol else 2e-5) and abs(rs - rec["rowsum_abs_max"]) < 1e-6
        if cid == "D1":
            report("D1", abs(r_e - claim) <= tol and methods_ok and rec_ok,
                   f"{label}, CFL {cfl}: {nums}; claim {claim} +- {tol:g}, |rho_eig - claim| = {abs(r_e - claim):.1e}")
        if kind == "gauss":
            report("C5", r_e > 1 + 1e-6 and methods_ok and rec_ok,
                   f"KSF Gaussian, no nugget, CFL {cfl}: rho(A) = {r_e:.8f} > 1 (Gelfand {g_ex:.8f}; record {rec['rho']:.8f})")
            keep[cfl] = AT
        if kind == "matern":
            report("C5", r_e > 1 + 1e-6, f"Matern-5/2 ell = 5h is measured too: rho(A) = {r_e:.8f} at CFL 1 (> 1)")
        del AT

    section("C5: one viscous step D(s) = (I - s Lap~)^-1 after the advection step, s = 4.05e-3 x CFL")
    v = np.random.default_rng(1).standard_normal(N * N)
    dres = max(float(np.max(np.abs(apply_I_minus_sLap(visc_matrix(s, N) @ v, s, N) - v))) for s in (2.025e-3, 8.1e-3))
    report("C5", dres < 1e-12,
           f"the dense D(s) inverts the periodic 5-point operator: max|(I - s Lap~) D(s) v - v| = {dres:.1e} "
           f"for a random v, s = 2.025e-3 and 8.1e-3")
    for cfl in (0.5, 1.0, 2.0):
        s = 4.05e-3 * cfl
        r = rho_eig(visc(keep[cfl], s, N))
        report("C5", r <= 1 + 1e-9,
               f"KSF Gaussian CFL {cfl}, nu dt/h^2 = {s:.5f}: rho(D A) = 1 - {1 - r:.3e} <= 1 "
               f"(the claim names CFL 1; CFL 0.5 and 2 are its 'scaled with dt' reading)")

    section("D3: smallest s with rho(D(s) A) <= 1 + 1e-9 (N = 32, CFL 1, KSF Gaussian)")
    AT = keep[1.0]
    del keep[0.5], keep[2.0]
    t0 = time.time()

    def f(s):
        return rho_eig(visc(AT, s, N)) - (1 + 1e-9)
    lo, hi = 0.0, 0.01
    f_lo, f_hi = f(lo), f(hi)
    bracket_ok = f_lo > 0 >= f_hi
    while bracket_ok and hi - lo > 1e-4 * hi:              # bisection: f(lo) > 0 >= f(hi) throughout
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    s_star = hi
    below = [f_lo] + [f(s_star * j / 10) for j in range(1, 10)] + [f(0.98 * s_star)]
    above = f(1.02 * s_star)
    rec = e3v["tg|N32|cfl1.0|gauss_ksf_0.955h"]
    report("D3", bracket_ok and abs(s_star / 0.00281 - 1) <= 0.02 and min(below) > 0 and above <= 0
           and abs(s_star / rec["s_star"] - 1) <= 0.02,
           f"s* in [{lo:.7f}, {hi:.7f}] by bisection (claim 0.00281 +- 2%, record {rec['s_star']:.7f}); "
           f"rho(D(s)A) - 1 - 1e-9 > 0 at s = 0, 0.1 s*, ..., 0.9 s*, 0.98 s* (min {min(below):.2e}) and <= 0 "
           f"at 1.02 s* ({above:.2e}), so no smaller s on that grid passes ({time.time() - t0:.1f} s)")
    re_h = 1.0 / s_star
    report("D3", abs(re_h / 356 - 1) <= 0.02 and abs(re_h / rec["Re_h_star"] - 1) <= 0.02,
           f"U h/nu = CFL/s* = {re_h:.2f} (claim about 356, record {rec['Re_h_star']:.2f})")
    report("C5", s_star < 4.05e-3,
           f"consistent with D3: the viscous number 4.05e-3 at CFL 1 exceeds the threshold s* = {s_star:.6f}")
    del AT, keep

    section("D2: refinement, KSF Gaussian ell = 6/N at CFL 1 (computed first, see above)")
    for N2, claim in ((24, 1.00530), (40, 1.00305)):
        r_e, g_up, g_ex, rs, secs = d2[N2]
        rec = e3[f"tg|N{N2}|cfl1.0|gauss_ksf_0.955h"]
        report("D2", abs(r_e - claim) <= 2e-5 and abs(r_e - g_ex) < 1e-6 and g_up >= r_e - 1e-12
               and abs(r_e - rec["rho"]) <= 2e-5 and abs(rs - rec["rowsum_abs_max"]) < 1e-6,
               f"N = {N2}: rho_eig = {r_e:.10f}, Gelfand upper bound {g_up:.10f}, extrapolated {g_ex:.10f}; "
               f"claim {claim:.5f} +- 2e-5 (|diff| {abs(r_e - claim):.1e}); record {rec['rho']:.10f}; max row sum {rs:.8f} (record "
               f"{rec['rowsum_abs_max']:.8f}) ({secs:.1f} s)")


# =============================================================================================
# 7. D4: nugget on a 512^2 torus
# =============================================================================================

def part_d4():
    section("D4: Matern-5/2 kernel matrix on a periodic 2-D grid, h = 1, sigma^2 = 0.16, 512^2 torus")
    e5 = load_json("e5_nugget.json")["refine"]
    Nt = 512
    k = np.arange(Nt)
    dmin = np.minimum(k, Nt - k).astype(float)
    R = np.hypot(dmin[:, None], dmin[None, :])
    out = {}
    for ell in (9.9, 19.8):
        t = np.sqrt(5.0) * R / ell
        lam = np.real(np.fft.fft2(0.16 * (1 + t + t * t / 3) * np.exp(-t)))
        lmin, lmax = float(lam.min()), float(lam.max())
        at = np.unravel_index(np.argmin(lam), lam.shape)
        m = np.arange(-200, 201)

        def alias(xi1, xi2):       # lambda(xi) = sum_m khat(xi + 2 pi m), 2-D Matern-5/2 transform
            w1 = xi1 + 2 * np.pi * m
            w2 = xi2 + 2 * np.pi * m
            return float(np.sum(0.16 * 10 * np.pi * 5 ** 2.5 / ell ** 5
                                * (5 / ell ** 2 + w1[:, None] ** 2 + w2[None, :] ** 2) ** (-3.5)))
        a_min, a_max = alias(np.pi, np.pi), alias(0.0, 0.0)
        loss = 1e-8 / (lmin + 1e-8)
        out[ell] = (lmin, lmax, loss)
        print(f"      ell = {ell}: FFT lambda_min = {lmin:.10e} at index {tuple(int(i) for i in at)}, "
              f"aliasing sum at the corner {a_min:.10e}; lambda_max = {lmax:.8f} (aliasing sum {a_max:.8f})")
        rec = e5[str(ell)]
        ok2 = abs(lmin / a_min - 1) < 1e-5 and abs(lmax / a_max - 1) < 1e-9
        rec_ok = (abs(lmin / rec["lam_min"] - 1) < 1e-5 and abs(lmax / rec["lam_max"] - 1) < 1e-9
                  and abs(loss / rec["corner_loss_per_step"] - 1) < 1e-5)
        if ell == 9.9:
            report("D4", abs(lmin / 3.46e-7 - 1) <= 0.05 and abs(loss / 0.028 - 1) <= 0.05 and ok2 and rec_ok,
                   f"ell = 9.9: lambda_min = {lmin:.5e} (claim 3.46e-7 +- 5%; record {rec['lam_min']:.5e}; aliasing "
                   f"sum {a_min:.5e}), corner loss eps/(lambda_min+eps) at eps = 1e-8 = {loss:.5f} (claim 0.028 +- 5%; "
                   f"record {rec['corner_loss_per_step']:.5f})")
        else:
            report("D4", abs(loss / 0.48 - 1) <= 0.05 and ok2 and rec_ok,
                   f"ell = 19.8: lambda_min = {lmin:.5e} (record {rec['lam_min']:.5e}; aliasing sum {a_min:.5e}), corner "
                   f"loss = {loss:.5f} (claim 0.48 +- 5%; record {rec['corner_loss_per_step']:.5f})")
    cond_ratio = (out[19.8][1] / out[19.8][0]) / (out[9.9][1] / out[9.9][0])
    report("D4", abs(cond_ratio / 127 - 1) <= 0.05 and abs(cond_ratio / e5["cond_ratio"] - 1) < 1e-4,
           f"cond(K) ratio ell 19.8 vs 9.9 = {cond_ratio:.3f} (claim about 127 +- 5%; record {e5['cond_ratio']:.3f}); "
           f"cond = {out[9.9][1] / out[9.9][0]:.4e} and {out[19.8][1] / out[19.8][0]:.4e}")


# =============================================================================================

def main():
    print("verify.py: check of PROBLEM.md Part C (C1-C5) and Part D (D1-D6)")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, mpmath {mp.__version__}; "
          f"VECLIB_MAXIMUM_THREADS={os.environ.get('VECLIB_MAXIMUM_THREADS')}")
    # the large float64 matrices come first, before the high-precision parts fill the heap with small objects
    part_exact()
    part_tg()
    part_d4()
    part_1d()
    part_2d()
    part_cs_series()
    part_c3()
    part_e2()
    section("Summary")
    for cid in CLAIMS:
        oks = STATUS.get(cid, [])
        print(f"{cid}: {'PASS' if oks and all(oks) else 'FAIL'} ({sum(oks)}/{len(oks)} checks)")
    for cid, desc in EXTRA.items():
        oks = STATUS.get(cid, [])
        print(f"{cid}: {'PASS' if oks and all(oks) else 'FAIL'} ({sum(oks)}/{len(oks)} checks) -- {desc}")
    print(f"time {time.time() - T0:.0f} s, peak memory {peak_mb():.0f} MB")
    bad = [cid for cid in CLAIMS + tuple(EXTRA) if not (STATUS.get(cid) and all(STATUS[cid]))]
    if bad:
        print("FAILURES: " + ", ".join(bad))
        for line in FAILED_LINES:
            print("  " + line)
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
