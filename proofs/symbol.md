# The KSF advection step: five statements and their proofs

Setting (PROBLEM.md, Part B): periodic grid x_j = jh, j ∈ (ℤ/Nℤ)^d; stationary positive-definite kernel
κ(z) = Σ_η c(η) e^{iη·z}, η ∈ (2π/(Nh))ℤ^d, c(η) > 0; nugget ε ≥ 0; one step = interpolate with
(K(X,X) + εI)^{−1} and evaluate at x_j − a∆t, where a∆t = (p + θ)h, p ∈ ℤ^d, θ ∈ [0,1)^d. For ξ in the Brillouin zone
write c_m := c(ξ + 2πm/h), m ∈ ℤ^d, and e_ξ(x) = e^{iξ·x}.

## Theorem 1 (one-step multiplier)

On the grid, one step maps e_ξ to T(ξ)·e_ξ(· − a∆t), where

    T(ξ) = Σ_m c_m e^{−2πi m·θ} / (Σ_m c_m + ε N^{−d}).

In particular |T(ξ)| ≤ 1 for every ξ, every time step and every ε ≥ 0.

*Proof.* (i) Aliasing: if η = ξ + 2πm/h then e^{iη·x_j} = e^{iξ·x_j} e^{2πi m·j} = e^{iξ·x_j} for every grid point.
(ii) The kernel matrix acts on e_ξ by
(K e_ξ)(x_i) = Σ_j Σ_η c(η) e^{iη·(x_i − x_j)} e^{iξ·x_j} = Σ_η c(η) e^{iη·x_i} Σ_j e^{i(ξ − η)·x_j}.
The inner sum is N^d when η − ξ ∈ (2π/h)ℤ^d and 0 otherwise, so by (i) K e_ξ = λ(ξ) e_ξ with λ(ξ) = N^d Σ_m c_m.
(iii) Hence (K + εI)α = e_ξ gives α = e_ξ/(λ(ξ) + ε), and the interpolant is
s(y) = Σ_j κ(y − x_j) α_j = (λ + ε)^{−1} Σ_η c(η) e^{iη·y} Σ_j e^{i(ξ−η)·x_j} = N^d (λ + ε)^{−1} Σ_m c_m e^{i(ξ + 2πm/h)·y}.
(iv) At y = x_j − (p + θ)h, e^{i(ξ + 2πm/h)·y} = e_ξ(x_j − a∆t) e^{−2πi m·(p + θ)} = e_ξ(x_j − a∆t) e^{−2πi m·θ}.
Combining (iii) and (iv) gives the formula. Since c_m > 0, |Σ_m c_m e^{−2πi m·θ}| ≤ Σ_m c_m, so |T| ≤ 1. ∎

Classical ingredients: the symbol of cardinal interpolation (Buhmann 2003) and the von Neumann analysis of
semi-Lagrangian schemes; ℓ²-stability for translation-invariant reconstructions is Ferretti's (2010, 2013).

## Theorem 2 (the step dissipates what the grid cannot predict)

Let f be a centred Gaussian random field on the torus with covariance κ, written f = Σ_η √c(η) Z_η e_η with
independent standard complex Gaussian Z_η. For ξ in the Brillouin zone let W_ξ be the grid's ξ-mode of f and V_ξ the
grid's ξ-mode of the shifted field f(· − a∆t), both normalised by e_ξ:

    W_ξ = Σ_m √c_m Z_{ξ+2πm/h},    V_ξ = Σ_m √c_m Z_{ξ+2πm/h} e^{−2πi m·θ}.

Then the best linear predictor of V_ξ from all grid values of f is T(ξ)W_ξ (with ε = 0), and

    E|V_ξ − T(ξ)W_ξ|² / E|V_ξ|² = 1 − |T(ξ)|².

*Proof.* By (i), the grid values of f are Σ_ξ W_ξ e_ξ(x_j), and the W_ξ for different ξ involve disjoint sets of Z_η,
so they are independent; the best linear predictor of V_ξ from the grid uses W_ξ alone. For jointly Gaussian
mean-zero variables, it is (Cov(V,W)/Var W) W with error variance Var V − |Cov(V,W)|²/Var W. Here
Var W = Var V = Σ_m c_m and Cov(V, W) = E[V W̄] = Σ_m c_m e^{−2πi m·θ}, so the coefficient is T(ξ) (Theorem 1, ε = 0),
and the error variance divided by Var V is 1 − |Σ_m c_m e^{−2πi m·θ}|²/(Σ_m c_m)² = 1 − |T|². ∎

Reading: one step multiplies the mode's energy by |T|², and 1 − |T|² is the share of the shifted mode's variance that
the grid values cannot predict (the kriging variance of that mode). With ε > 0, the same computation with grid values
observed in noise of variance ε N^{−d} per mode gives T as the regression coefficient, and the relative posterior
variance becomes 1 − |T|² (Σ_m c_m + ε N^{−d}) / Σ_m c_m.

## Theorem 3 (one family from Stable Fluids to KSF, 1-D)

Let d = 1 and c(η) = (κ_M² + η²)^{−s} with an integer s ≥ 1 (Matérn with ν = s − 1/2, κ_M = √(2ν)/ℓ), ε = 0. For
fixed θ, ξ and κ_M, as h → 0,

    1 − |T(ξ)| = C_s(θ) · (h²(κ_M² + ξ²))^s · (1 + O(h²)),   C_s(θ) = (−1)^{s+1} [B_2s(0) − B_2s(θ)] / (2s)!.

So C_1 = θ(1 − θ)/2, C_2 = θ²(1 − θ)²/24, C_3 = θ²(1 − θ)²(1 + 2θ(1 − θ))/1440.

*Proof.* Write w_m = c_m/Σ_k c_k, so T = Σ_m w_m e^{−2πi mθ} and Re T = 1 − Σ_{m≠0} w_m (1 − cos 2πmθ). For m ≠ 0,
c_m/c_0 = ((κ_M² + ξ²)/(κ_M² + (ξ + 2πm/h)²))^s = (h²(κ_M² + ξ²)/(2πm)²)^s (1 − sξh/(πm) + O(h²/m²)), and
w_m = (c_m/c_0)(1 + O(h^{2s})). The O(h) term is odd in m while 1 − cos 2πmθ is even, so it cancels in the sum, and
Σ_{m≠0} w_m (1 − cos 2πmθ) = (h²(κ_M² + ξ²))^s Σ_{m≠0} (1 − cos 2πmθ)/(2πm)^{2s} · (1 + O(h²)). Also
Im T = −Σ_m w_m sin 2πmθ is O(h^{2s+1}) by the same odd–even argument, so |T| = Re T + O(h^{4s}). Finally the classical
Fourier series of the Bernoulli polynomials, Σ_{m≥1} cos(2πmθ)/m^{2s} = (−1)^{s+1}(2π)^{2s} B_2s(θ)/(2·(2s)!) for
0 ≤ θ ≤ 1, gives Σ_{m≠0}(1 − cos 2πmθ)/(2πm)^{2s} = (−1)^{s+1}[B_2s(0) − B_2s(θ)]/(2s)!. ∎

Why "one family": in the flat limit κ_M → 0 the cardinal interpolant with c(η) = |η|^{−2s} is the cardinal spline of
degree 2s − 1. For s = 1 it is the hat function, so the step is exactly Stable Fluids' linear interpolation, and
C_1 = θ(1 − θ)/2 is the upwind dissipation. (With c(η) = |η|^{−2} for η ≠ 0 and a finite c(0) > 0, the step is exactly
linear interpolation on data with zero mean: the interpolant through δ_{j0} − 1/N is Σ_n Λ(x − nN) − 1/N, Λ the hat
function; the mean itself is damped, since T(0) has modulus below 1 when c(0) is finite.) s = 2 is the cubic spline;
s = 3 is the flat limit of KSF's Matérn-5/2 in
1-D. The smoothness s sets the order 2s of the implicit dissipation, ℓ (through κ_M) sets where it starts, and the CFL
fraction θ sets its strength. In d dimensions the same proof gives the lattice sum
C_s(θ) = Σ_{m ∈ ℤ^d∖0} (1 − cos 2πm·θ)/|2πm|^{2s} with s = ν + d/2.

## Statement 4 (nugget and conditioning)

With ε > 0 the grid values of mode ξ are multiplied by λ(ξ)/(λ(ξ) + ε), where λ(ξ) = N^d Σ_m c_m is the eigenvalue of
K(X,X) on e_ξ (Theorem 1, θ = 0). For the Matérn kernel of variance σ², smoothness ν > 0 and length ℓ in d dimensions,
on a grid with N ≥ 2 and ℓ/h ≥ 1,

    λ_min ≍ σ² (h/ℓ)^{2ν},    λ_max ≍ σ² (ℓ/h)^d,    cond(K) ≍ (ℓ/h)^{2ν+d},

where A ≍ B means c ≤ A/B ≤ C with positive constants c, C that depend only on ν and d. So the factor λ/(λ + ε) of
the worst-placed mode depends only on ℓ/h and ε/σ², and keeping ℓ/h fixed under refinement, or scaling ε like
σ²(h/ℓ)^{2ν}, keeps the nugget's effect fixed. This is the periodic-grid case, with matching upper and lower bounds, of
the known bounds on the smallest eigenvalue and the condition number of kernel matrices for kernels of Sobolev type
(Schaback, Adv. Comput. Math. 3 (1995) 251–264; Wendland, *Scattered Data Approximation* (2005), §12.2).

*Proof.* The Matérn kernel on ℝ^d has spectral density S(ω) = σ² A ℓ^{−2ν} (2ν/ℓ² + |ω|²)^{−(ν+d/2)}, where A > 0
depends only on ν and d. By Poisson summation its periodisation has c(η) = S(η)/L^d, so with N/L = 1/h,
λ(ξ) = h^{−d} Σ_m S(ξ + 2πm/h). Write p = 2ν + d > d, so Σ_{m≠0} |m|^{−p} < ∞.
(i) Upper bound on every λ(ξ). For ξ in the zone, |ξ_i + 2πm_i/h| ≥ (2|m_i| − 1)π/h ≥ π|m_i|/h whenever m_i ≠ 0, so
|ξ + 2πm/h| ≥ π|m|/h. Since S is decreasing in |ω| and S(ω) ≤ σ²Aℓ^{−2ν}|ω|^{−p},
λ(ξ) ≤ h^{−d}[S(0) + σ²Aℓ^{−2ν}(h/π)^p Σ_{m≠0}|m|^{−p}] = σ²A[(2ν)^{−p/2}(ℓ/h)^d + π^{−p}(Σ_{m≠0}|m|^{−p})(h/ℓ)^{2ν}]
≤ C σ²(ℓ/h)^d, using ℓ/h ≥ 1.
(ii) Lower bound on λ_max: λ(0) ≥ h^{−d}S(0) = σ²A(2ν)^{−p/2}(ℓ/h)^d.
(iii) Lower bound on every λ(ξ): |ξ|² ≤ dπ²/h² and 2ν/ℓ² ≤ 2ν/h², so λ(ξ) ≥ h^{−d}S(ξ)
≥ σ²A ℓ^{−2ν} h^{−d} ((2ν + dπ²)/h²)^{−p/2} = σ²A(2ν + dπ²)^{−p/2}(h/ℓ)^{2ν}.
(iv) Upper bound on λ_min: take ξ* with every coordinate 2π⌊N/2⌋/(Nh) ∈ [π/(2h), π/h] (N ≥ 2). For each m and i,
|ξ*_i + 2πm_i/h| ≥ (π/(2h)) max(1, |m_i|), so |ξ* + 2πm/h| ≥ (π/(2h)) M(m) with M(m) = max_i max(1, |m_i|), and
λ(ξ*) ≤ h^{−d}σ²Aℓ^{−2ν}(2h/π)^p Σ_m M(m)^{−p} = σ²A(2/π)^p (Σ_m M(m)^{−p}) (h/ℓ)^{2ν}. The sum is finite: 3^d
vectors m have M(m) = 1, and for k ≥ 2 the vectors with M(m) = k number (2k + 1)^d − (2k − 1)^d ≤ 2d(2k + 1)^{d−1},
while p − (d − 1) = 2ν + 1 > 1.
Together, λ_min ≍ σ²(h/ℓ)^{2ν}, λ_max ≍ σ²(ℓ/h)^d, and cond(K) = λ_max/λ_min ≍ (ℓ/h)^{2ν+d}. ∎

## Statement 5 (how much a step can grow when the velocity varies)

Let X = (x_j) be the grid and Y = (y_j) the departure points of one step (any points, as many as grid points), and
let A = K(Y,X) K(X,X)^{−1} be the step matrix with ε = 0, where K(Y,X)_{ij} = κ(y_i − x_j) and so on. Then

    ρ(A)² ≤ λ_max( K(X,X)^{−1} K(Y,Y) ),

where ρ is the spectral radius, and the right side is 1 when Y is X shifted by a constant. So a step can grow only if
some combination of the field's values at the departure points has more prior variance than the same combination at
the grid points.

*Proof.* The kernel matrix of the points X ∪ Y is positive semidefinite, and K(X,X) is positive definite (its
eigenvalues are the λ(ξ) > 0 of Theorem 1). By the Schur complement, K(Y,X) K(X,X)^{−1} K(X,Y) ⪯ K(Y,Y), that is,
A K(X,X) A* ⪯ K(Y,Y). Let P = K(X,X)^{1/2} and B = P^{−1} A P, which is similar to A. Then
B B* = P^{−1} A K(X,X) A* P^{−1} ⪯ P^{−1} K(Y,Y) P^{−1}, so
ρ(A)² = ρ(B)² ≤ ‖B‖² = λ_max(B B*) ≤ λ_max(P^{−1} K(Y,Y) P^{−1}) = λ_max(K(X,X)^{−1} K(Y,Y)),
the last step because the two matrices are similar. If Y = X + c then K(Y,Y) = K(X,X) and the right side is 1. ∎

In probabilistic terms, if f is a Gaussian process with covariance κ then A f(X) = E[f(Y) | f(X)], and the first
inequality says that the conditional mean varies less than f(Y) itself. The bound is far from tight: on the
Taylor–Green cell of result 4 at CFL 1 it allows ρ² ≤ 3.21 for the KSF Gaussian and 3.32 for Matérn-5/2, against
measured values of 1.008 and 1.004 (`src/e8_bound.py`, `results/e8_bound.json`).

## Sources and checks

Theorem 1 assembles classical facts (see the references above). Theorem 2 is related to the reading of
discretization error as information loss in Owhadi's *Gaussian Process Hydrodynamics* (arXiv:2209.10707, §6), where
the loss is measured by the residual of the discretized flow. Here, for one step at constant velocity without nugget,
the loss is a posterior variance. Statement 4 is the periodic-grid case of Schaback's and Wendland's bounds (cited
above). Theorems 1–3 and
Statement 4 were checked numerically and by the independent checker `verify.py`; Statement 5 by `src/e8_bound.py`.
