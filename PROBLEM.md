# Problem statement: the advection step of Kernelized Stable Fluids

Source: L. Scholz, A. Bacho, H. Owhadi, *Kernelized Stable Fluids for simulating physically accurate solutions*,
arXiv:2611.03263**v2** (8 Nov 2026), https://arxiv.org/abs/2611.03263. Page numbers are PDF pages of v2 (26 pages).
Quotations are verbatim; ellipses mark omissions. Everything after Part A is a definition made for this project, labelled as such.

## Part A. What the source says (quoted)

**A1. The original Stable Fluids step that KSF modifies** (Algorithm 2.1 "Stable Fluids", p. 4). KSF-Chol keeps this
structure and only replaces its interpolation by kernel interpolation (§2.2, p. 4), solving for the kernel coefficients
from uforce once per step (eq. 2.37, p. 10). Each time step: forcing `uforce = un + ∆t f`; advection
`xmid = x − (∆t/2) uforce(x)`, `x∗ = x − ∆t uforce(xmid)`, `uadv(x) = uforce(x∗)` (comments: "interpolation of uforce at
off-grid points xmid", "… at off-grid points x∗"); diffusion `(I − ν∆t ∆) udiff = uadv` "solved by linear PyFishPack solver"; projection `∆q = ∇ · udiff`,
`un+1 = udiff − ∇q`.

**A2. The kernel interpolant** (eq. 2.3, p. 4): "ψ(uX)(y) = Σ_{j=1}^{N} αj K(y, xj) = K(y, X)K(X, X)^{−1} uX, y ∈ Ω",
with "K(X, X)ij = K(xi, xj)" and "the kernel system (2.5) K(X, X)α = uX" (p. 5). The observation points are "equidistant
Cartesian grid points" (p. 5).

**A3. Backtracking** (eq. 2.7, p. 5): "Ymid = Xgrid − (∆t/2) u(Xgrid), Ydep = Xgrid − ∆t u(Ymid)", second-order
Runge–Kutta; "the off-grid velocity u(Ymid) is evaluated by the kernel interpolation. A second interpolation u(Ydep)
gives the velocity at the desired backtracked points."

**A4. Nugget** (App. A, p. 21): "A regularization nugget εnug = 10^−8 is added to the diagonal of the kernel matrix in
order to improve its conditioning and to stabilize the subsequent linear solves."

**A5. Kernel choice** (App. A, p. 21): "For the energy-cascade and merging-vortices test cases, we use a Gaussian kernel
whose length scale ℓ scales with the spatial grid spacing dx = Lx/Nx and dy. For the von Kármán benchmark, we use a
Matérn kernel with smoothness νk = 5/2, length scale ℓ = 0.22, and amplitude σK = 0.4. For the sphere benchmark, we use
νK = 5/2, ℓ = 0.12, and σK = 1.0. The parameters were selected empirically. The Gaussian kernel produced non-physical
oscillatory artifacts in the higher-Reynolds-number test cases."

**A6. The periodic Gaussian** (App. B.1, eqs. B.3–B.4, p. 22): "each point x = (x, y) is mapped to Φ(x) = (cos(2πx/Lx),
sin(2πx/Lx), cos(2πy/Ly), sin(2πy/Ly))" and "G(x, y) = exp(−‖Φ(x) − Φ(y)‖²/(2ℓ²))". The same kernel is used for the
merging vortices (App. B.2, p. 22).

**A7. The Matérn kernel** (eq. B.6, p. 23): "K(r) = σK² (1 + √5 r/ℓ + 5r²/(3ℓ²)) exp(−√5 r/ℓ), where r = ‖x − x′‖";
"A Gaussian kernel was also tested but led to numerical artifacts" (App. B.3, p. 23).

**A8. Parameters**:

| Test (source) | Domain | Grid | ν | ∆t | Kernel | ℓ | σK |
|---|---|---|---|---|---|---|---|
| Energy spectrum (Table 3, p. 22) | 2π × 2π | 150 × 150 | 0.001 | 0.01 | Gaussian (B.4) | 0.04 ¹ | – |
| Merging vortices (Table 4, p. 22) | π × π | 120² | 10⁻³ | 0.01 | Gaussian (B.4) | 0.05 ¹ | – |
| Von Kármán (Table 5, p. 23) | 4 × 2 | 180 × 90 | 0.002 | 0.001 | Matérn (B.6) | 0.22 | 0.4 |
| Sphere, Re = 1000 (Table 6, p. 24) | 4.0 × 2.0 × 2.0 | 180, 90, 90 | 0.00034 | 0.01 | Matérn-5/2 | 0.12 | 1.0 |

¹ The Gaussian ℓ of (B.4) is in embedding units: its physical width is ℓL/(2π) = 0.04 and 0.025, about 0.95 dx in
both tests (ℓN = 6 in both tables). The Matérn ℓ values are physical lengths. The two Gaussian tests run in
vorticity–streamfunction form (p. 11; App. B.1 "We adapt the Stable Fluids algorithm to the vorticity formulation",
p. 22; B.2), so there the advected field is the vorticity ω, not the velocity.
The sphere test gives "Uinlet 1.0" and "Sphere radius Rs 0.17" (Table 6, p. 24). The von Kármán test gives the inlet
velocity only as "u = Uin" (eq. B.5, p. 23); its value is not stated.

**A9. Statements addressed here**: the CFL remark, "The semi-Lagrangian advection step is not explicitly amenable to the
conventional CFL stability restriction. The KSF-Chol implementation nevertheless exhibits practical time-step
restrictions at high Reynolds numbers; in our simulations, artifact-free solutions required the CFL number to remain
approximately below unity." (§3.2.3, p. 15); the outlook, "Further studies could also consider substantially higher
Reynolds numbers in order to test the algorithm's versatility and robustness." (§4, p. 19). The paper contains no
von Neumann or amplification-factor analysis (searched for both terms, 2 Dec). It never defines its CFL number
(pp. 15, 17); App. A is titled "Numerical parameters and stability criteria" but states no criterion. Related claims:
the method keeps "the stable fractional-step structure" (p. 1) and "the stable solver architecture" (p. 18).

## Part B. Definitions for this project (not from the source)

**B1. Grid.** Periodic grid X = {x_j = j h : j ∈ (ℤ/Nℤ)^d} on [0, L)^d with L = Nh, d = 1, 2 or 3. Fourier modes
e_ξ(x) = e^{iξ·x} with ξ = 2πk/L, k ∈ ℤ^d, and the half-open Brillouin zone −π/h < ξ_i ≤ π/h (so the Nyquist mode is
counted once).

**B2. Kernels.** Stationary K(x, y) = κ(x − y), positive definite, periodised (κ_per(z) = Σ_{n ∈ ℤ^d} κ(z + nL)), with
Fourier coefficients c(ξ) > 0, so that κ_per(z) = Σ_ξ c(ξ) e^{iξ·z} over ξ ∈ (2π/L) ℤ^d. The Matérn kernel of smoothness
ν_K (written ν_K, as in the paper, to keep ν for viscosity) in dimension d has c(ξ) ∝ (2ν_K/ℓ² + |ξ|²)^{−(ν_K + d/2)}. Write
s = ν_K + d/2 and κ_M = √(2ν_K)/ℓ. The KSF periodic Gaussian
(A6) in 1-D is exp(−(1 − cos(2πz/L))/ℓ²) after expanding ‖Φ(x) − Φ(y)‖² = 2 − 2cos(2π(x − y)/L) per coordinate
(note: (B.4) has 2ℓ² in the denominator and the expansion gives 2(1 − cos), so G = exp(−(1 − cos(2π z/L))/ℓ²) per
coordinate); its Fourier coefficients are e^{−1/ℓ²} I_k(1/ℓ²) (modified Bessel functions).

**B3. The interpolation step with constant velocity a.** For data u on X, the interpolant
s = K(·, X)(K(X, X) + εI)^{−1} u (ε = nugget, A2 + A4), and the advected values (S u)_j = s(x_j − a∆t). Write
a∆t = (p + θ)h componentwise with p ∈ ℤ^d and θ ∈ [0, 1)^d.

**B4. Transfer function.** T(ξ) := (S e_ξ)(x_j) / e_ξ(x_j − a∆t), i.e. the factor by which one step multiplies the mode
ξ relative to the exact shift.

**B5. Posterior variance.** Let f = Σ_η √c(η) Z_η e_η with independent standard complex Gaussian Z_η (covariance
κ_per). For ξ in the zone and c_m := c(ξ + 2πm/h), m ∈ ℤ^d, put W_ξ = Σ_m √c_m Z_{ξ+2πm/h} (what the grid sees of f at
ξ) and V_ξ = Σ_m √c_m Z_{ξ+2πm/h} e^{−2πi m·θ} (the same for the shifted field f(· − a∆t)). The posterior-variance ratio
is E|V_ξ − T(ξ)W_ξ|²/E|V_ξ|², with T(ξ)W_ξ the best linear predictor of V_ξ from the grid values (ε = 0).

**B6. Bernoulli polynomials** B_n(x) with B_2(x) = x² − x + 1/6 and B_6(x) = x⁶ − 3x⁵ + (5/2)x⁴ − (1/2)x² + 1/42.

**B7. Variable velocity.** On [0, 2π)², the Taylor–Green cell u(x, y) = (sin x cos y, −cos x sin y). Departure points by
integrating dx/dt = u backwards over ∆t (exact up to RK4 with many substeps, not the paper's RK2, to isolate the
interpolation). The step matrix A = K(Y, X)(K(X, X) + εI)^{−1}; CFL := max|u| ∆t / h. Growth per step := spectral radius
ρ(A). The viscous step: D = (I − ν∆t ∆_h)^{−1} with the 5-point Laplacian ∆_h on the periodic grid (a stand-in for
"(I − ν∆t ∆) udiff = uadv", A1).

## Part C. What is claimed

C1 (closed form): T(ξ) = Σ_m c(ξ + 2πm/h) e^{−i 2π m·θ} / (Σ_m c(ξ + 2πm/h) + ε/N^d), m ∈ ℤ^d, for the normalisation of
B2 in which the kernel matrix's eigenvalue at ξ is N^d Σ_m c(ξ + 2πm/h); hence |T| ≤ 1.
C2 (posterior variance): without nugget, 1 − |T(ξ)|² equals the ratio in B5.
C3 (Bernoulli constants, 1-D, Matérn-ν_K with s = ν_K + 1/2 an integer, no nugget): for fixed θ, ξ and κ_M, as h → 0,
1 − |T(ξ)| = C_s(θ) (h²(κ_M² + ξ²))^s (1 + O(h²)) with C_s(θ) = (−1)^{s+1}[B_2s(0) − B_2s(θ)]/(2s)!; in particular
C_1 = θ(1 − θ)/2 (linear interpolation) and C_3 = θ²(1 − θ)²(1 + 2θ(1 − θ))/1440. Scope: C_3 is the constant of the
1-D Matérn-5/2 only; the paper's Matérn-5/2 has s = 3.5 in 2-D and s = 4 in 3-D (lattice-sum constants), and its
Matérn tests are not periodic (eqs. B.5, B.7).
C4 (nugget): T_ε(ξ) = T_0(ξ)·λ(ξ)/(λ(ξ) + ε), λ(ξ) = N^d Σ_m c_m the kernel matrix's eigenvalue; at zero shift the
step multiplies e_ξ by λ/(λ + ε).
C5 (variable velocity, measured): with the KSF periodic Gaussian at ℓ = 6/N (the paper's rule ℓN = 6; N = 32) and no
nugget, ρ(A) > 1 on the Taylor–Green cell at CFL = 0.5, 1 and 2, while ρ(DA) ≤ 1 for a viscous step with
ν∆t/h² = 4.05 × 10⁻³ at CFL 1 (the cylinder test's 0.002 · 0.001/(4/180)², scaled with ∆t at other CFL), at each of
CFL = 0.5, 1 and 2. The cylinder test
itself used the Matérn kernel, not the Gaussian (p. 23); the Matérn kernels are measured too. Numbers in `results/`.

## Part D. Measured numbers (values in `results/`, checked by `verify.py`)

D1 (C5, growth with variable velocity; B7 setting, N = 32, no nugget, eigenvalues of the dense step matrix): spectral
radius ρ(A) per step on the Taylor–Green cell at CFL = 1 for the kernels: bilinear interpolation (ρ = 1 to 1e-9); KSF
periodic Gaussian with ℓ = 6/N in the embedding (eq. B.4 per coordinate, product over coordinates) ρ = 1.00395;
isotropic Matérn-5/2 (eq. B.6, periodised by summing images, σ_K = 1) with ℓ = 5h, ρ = 1.00207; and the KSF Gaussian at
CFL 2, ρ = 1.00778. Tolerance 2e-5. Records: `results/e3_growth.jsonl` (keys "tg|N32|cfl1.0|bilinear",
"tg|N32|cfl1.0|gauss_ksf_0.955h", "tg|N32|cfl1.0|matern2.5_5h", "tg|N32|cfl2.0|gauss_ksf_0.955h").
D2 (refinement): KSF Gaussian at CFL 1 with N = 24 and N = 40: ρ = 1.00530 and 1.00305 (tolerance 2e-5).
D3 (viscous threshold, N = 32, CFL 1, KSF Gaussian): with D(s) = (I − s ∆̃)^{−1}, ∆̃ = h²∆_h the 5-point Laplacian in grid
units (s = ν∆t/h²), the smallest s with ρ(D(s)A) ≤ 1 + 1e-9 is s* = 0.00281 (tolerance 2%); so U h/ν = CFL/s* ≈ 356.
D4 (nugget, Statement 4): on a periodic 2-D grid with h = 1, σ² = 0.16, Matérn-5/2 with ℓ = 9.9: λ_min of the kernel
matrix (via FFT of the kernel sampled on a 512² torus) is 3.46e-7 and the per-step corner loss ε/(λ_min + ε) at
ε = 1e-8 is 0.028; with ℓ = 19.8 it is 0.48 and cond(K) is about 127 times larger (tolerances 5%).
D5 (Theorem 3 numbers): C_1(½) = 1/8, C_3(½) = 1/15360 (exact), and at ξh = 2π/10, θ = ½ the ratio
C_1(½)(ξh)²/(C_3(½)(ξh)⁶) ≈ 12,319 (to 1 in the last digit).
D6 (selection arithmetic, [COS21] Thm 2.7 applied): for a field with |û(k)|² ∝ k^{−2s}, s = (α + d − 1)/2 for an energy
spectrum k^{−α}; empirical Bayes → t = s, Kernel Flows → (s − d/2)/2: (d, α) = (2, 3) gives s = 2, KF 0.5;
(3, 5/3) gives s = 11/6, KF 1/6 (exact rationals).
