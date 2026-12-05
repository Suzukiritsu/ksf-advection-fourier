# What one advection step of Kernelized Stable Fluids does, wave by wave

*Kernelized Stable Fluids* (KSF; L. Scholz, A. Bacho, H. Owhadi, [arXiv:2611.03263](https://arxiv.org/abs/2611.03263))
keeps Stam's Stable Fluids but replaces the linear interpolation in its advection step by kernel interpolation. The
paper reports that its kernel parameters "were selected empirically" and that "the Gaussian kernel produced
non-physical oscillatory artifacts in the higher-Reynolds-number test cases" (App. A). I asked what the advection step
does to each wave, and when it can make a wave grow. For constant velocity on a uniform periodic grid the answer is a
formula. For velocity that varies in space I measured it. Everything here re-implements the step itself, since the
paper's code is not public.

## Results

**1. One step multiplies each Fourier mode by a known factor.** On a uniform grid (spacing h, dimension d), with constant velocity a, departure offset θh (θ the fractional part of a∆t/h), a stationary kernel with Fourier
transform K̂ ≥ 0 and nugget ε, one step multiplies the mode e^{iξ·x} by

    T(ξ) = Σ_m K̂(ξ + 2πm/h) e^{−2πi m·θ} / ( Σ_m K̂(ξ + 2πm/h) + ε h^d ),   m ∈ ℤ^d,

relative to the exact shift, so that |T| ≤ 1 ([proofs/symbol.md](proofs/symbol.md), Theorem 1). The ingredients are
classical (the symbol of cardinal interpolation, Buhmann 2003; von Neumann analysis of semi-Lagrangian schemes;
stability for translation-invariant reconstructions, Ferretti 2010, 2013). A dense implementation of the step agrees
with the formula to 1e-9–1e-14 in 1-D and 2e-12 in 2-D (`src/e1_closed_form.py`).

**2. The energy a step removes from a mode is a posterior variance.** Treat the field as a Gaussian process with the
kernel as its covariance. I proved that, without nugget, 1 − |T(ξ)|² equals the relative posterior variance of the
shifted mode given the grid values, that is, the share of its variance that no linear prediction from the grid can
capture (Theorem 2). The proof is short, since the step is the conditional mean and T is then a correlation
coefficient. It is related to the reading of discretization error as information loss in Owhadi's *Gaussian Process
Hydrodynamics* ([arXiv:2209.10707](https://arxiv.org/abs/2209.10707), §6), where the loss is measured by the residual
of the discretized flow. Here, for one step at constant velocity, the loss is a posterior variance.

**3. In 1-D, linear interpolation and the Matérn kernels form one family.** For a Matérn kernel with s = ν + d/2 and
fixed θ, 1 − |T| ≈ C_s(θ)·(h²(κ² + |ξ|²))^s as h → 0, which is the symbol of the kernel's own precision operator
(κ² − ∆)^s times a constant (Theorem 3). I proved that in 1-D the constant is a Bernoulli polynomial,
C_s(θ) = (−1)^{s+1}[B_2s(0) − B_2s(θ)]/(2s)!, and that for s = 1 the flat-limit kernel moves data with zero mean
exactly as linear interpolation does (C₁ = θ(1 − θ)/2, the upwind dissipation of Stable Fluids). s = 2 gives the cubic
spline (θ²(1 − θ)²/24) and s = 3 the flat limit of KSF's Matérn-5/2 (θ²(1 − θ)²(1 + 2θ(1 − θ))/1440). In d dimensions
the constant is a lattice sum instead. At θ = ½, a wave ten cells long loses about 10,000 times more amplitude per step
with linear interpolation than with the s = 3 kernel (exact sums; the leading-order formula gives 12,300)
(`src/e2_bernoulli.py`). At long wavelengths, smoothness sets the order of this implicit hyperviscosity, the length
scale ℓ (through κ = √(2ν)/ℓ) where it starts, and the CFL fraction θ its strength, which therefore varies with the
local velocity.

**4. When the velocity varies, the step can amplify.** I measured the spectral radius of one step on a Taylor–Green
cell (32² grid, exact backtracking, no nugget):

| Kernel | CFL 0.25 | CFL 0.5 | CFL 1 | CFL 2 |
|---|---|---|---|---|
| bilinear (Stable Fluids) | 1 | 1 | 1 | 1 |
| KSF periodic Gaussian (ℓ = 6/N, about 0.95 cells) | 1.0022 | 1.0026 | 1.0040 | 1.0078 |
| Matérn-3/2, 5 cells | ≈ 1 | ≈ 1 | 1.0001 | 1.0003 |
| Matérn-5/2, 5 cells | 1.0002 | 1.0002 | 1.0021 | 1.0042 |

Within each family a longer kernel grows more, and at the same length the smoother Matérn kernel grows more (5/2
against 3/2 at 2, 5 and 10 cells). The Gaussian grows most although it is the shortest kernel here
(`results/e3_growth.jsonl` also has 2 and 10 cells and a Gaussian of 1.5 cells). At CFL 1, power iteration confirms
the Gaussian and Matérn-5/2 values to four digits or more. For Matérn-3/2 it gives 1.00003, so that entry says only
that any growth is below about 10⁻⁴. For the Gaussian at CFL 1 the growth per step is about 0.020·∆t|∇u| on 24², 32²
and 40² grids, and this predicts the CFL 2 value (`src/e3_growth.py`). For the Gaussian a smaller time step does not
reduce the growth per unit time, which rises at CFL 0.5 and 0.25. For Matérn-5/2, going from CFL 1 to 0.5 cuts the
growth per step tenfold.

A viscous step, D = (I − ν∆t∆_h)⁻¹, removes the growth on this cell when U h/ν is below about 360 for the Gaussian (at
CFL 0.5 and 1 alike) and, for Matérn-5/2 at 5–10 cells, below about 480 at CFL 1 and 1,400–1,600 at CFL 0.5
(`src/e3_viscous.py`). The growth per step scales like ∆t|∇u| and the viscous
damping at the grid scale like ν∆t/h², so the ratio that matters is |∇u|h²/ν (about 70 at the Gaussian's threshold
here), and U h/ν alone does not carry over to another flow (result 8 shows this). The paper's cylinder and sphere tests
run at U h/ν of about 11 (if the unstated inflow speed is 1) and 65, but their |∇u| near the obstacle is not known
here, so the numbers cannot be compared directly.

I also proved a bound for any positive-definite kernel and any departure points Y. With X the grid, one step's
spectral radius satisfies ρ(A)² ≤ λ_max(K(X,X)⁻¹K(Y,Y)), and the right side is 1 when the velocity is constant
(Statement 5). So a step can grow only if some combination of the field's values at the departure points has more
prior variance than the same combination at the grid points. The bound is loose. On the Taylor–Green cell at CFL 1 it
allows ρ² up to 3.21 for the Gaussian and 3.32 for Matérn-5/2, against measured values of 1.008 and 1.004, so it even
ranks these two kernels the wrong way (`src/e8_bound.py`). Taking the combination f(y_i) − f(y_j) shows that the right
side exceeds 1 as soon as the kernel correlates two departure points less than their grid points, which happens when
the flow pulls them apart. So for a deforming flow the bound cannot certify stability. A sharp growth law is open.

**5. The nugget is a spectral cut-off, and grid refinement moves it.** With nugget ε each mode keeps λ/(λ + ε), λ the
kernel matrix's eigenvalue. I proved that on the periodic grid, for Matérn kernels with ℓ ≥ h, the smallest eigenvalue
is of order σ²(h/ℓ)^{2ν} and cond(K) of order (ℓ/h)^{2ν+d}, with matching upper and lower bounds (Statement 4). This is
the periodic-grid case of known bounds for kernels of Sobolev type (Schaback 1995; Wendland 2005, §12.2). So keeping
ℓ/h fixed, or scaling ε like (h/ℓ)^{2ν}, keeps the nugget's effect fixed under refinement. In numbers: at ε = 1e-8 in 2-D a Gaussian crosses this limit from about 1.5 cells (21%
of modes cut at 2 cells, 96% at 9.9), Matérn-5/2 only near 20 cells, and halving h at the cylinder's ℓ = 0.22 raises
cond(K) 127 times and the per-step loss at the corner mode from 2.8% to 48% (`src/e4_budget.py`).

**6. Against each benchmark's own viscous step.** I compared the kernel's per-step loss with the viscous step's (on the
axis, at kh = π/4, π/2, 3π/4, 0.9π, π): cylinder (θ = 0.045) 4e-5, 0.003, 0.08, 0.41, 0.63, so viscosity dominates at
every scale; sphere (θ = 0.45) 0.0003, 0.03, 1.6, 13, 31, so the kernel acts as a grid-scale model on top of the
paper's WALE model.

**7. What data-driven kernel selection would pick.** I applied Chen, Owhadi and Stuart's consistency theorem for
empirical Bayes and Kernel Flow on lattice data ([arXiv:2005.11375](https://arxiv.org/abs/2005.11375), Thm 2.7) to
power-law spectra, that is, as if the field were a Gaussian sample with that spectrum, which is what the theorem
assumes. For 2-D velocity with E(k) ∝ k⁻³ empirical Bayes picks a kernel of regularity 2 (dissipation order 4, against
7 for KSF's Matérn-5/2) and Kernel Flow's limit falls below the admissible range; for 3-D Kolmogorov velocity, order
3.7 against 8. The kernel that best interpolates one snapshot is much rougher than the one KSF uses for time stepping.

**8. The double shear layer.** I ran the paper's vorticity form of the solver (App. B.1, with its RK2 backtracking)
on the double shear layer of Minion and Brown (thick and thin layers, 128² grid) against a 256² spectral reference
(`src/e7_*.py`). With viscosity (ν = 10⁻³, 10⁻⁴), all three kernels keep the vortices and spirals that linear
interpolation smears. On the thick layer their large-scale error at t = 2π is 0.13–0.21 against 0.39–0.51. The thin
layer is about 1.6 cells across on the 128² grid (3.2 on the reference grid), so it is not resolved. At ν = 10⁻⁴ all
schemes there have similar large-scale errors (0.76–0.79), and the kernels form extra vortices in the braids, 5–6
vortex regions against 3 in the reference ([figure](results/e7_thin_nu1e-4.png)). Their peak vorticity also ends
above the reference's, by 1.5% for the Gaussian and 0.4% for Matérn-5/2 at ν = 10⁻⁴, and by 4.0–4.6% for every kernel
at ν = 10⁻³.

Without viscosity (thick layer, to t = 4π), the exact flow keeps the largest vorticity fixed. With the paper's
Gaussian (0.95 cells) the computed maximum ends 17% too high at CFL 1 and 55% too high at CFL 0.5, and both runs are
still rising fast at the end (at CFL 1, from 1.03 to 1.17 over the last 16 steps). With Matérn-5/2 (5 cells) it stays
within about 1% (1.0102 at most), with Matérn-3/2 within 0.2%, and linear interpolation never exceeds it. Total
enstrophy falls with every kernel (to 0.91 and 0.92 of its initial value with the Gaussian), so the overshoot is a
local checkerboard at the grid scale in the braids, where the flow deforms the grid most per step
([figure](results/e7_inviscid.png)), and not growth of the whole field. The Matérn kernels show weaker noise at the
same places. Whether it comes from the growth of result 4
or from interpolation error that builds up over more steps is open. Halving the time step makes it worse for every
kernel, including Matérn-5/2 (1.0014 → 1.0085 at the end), whose growth per step on the Taylor–Green cell drops
tenfold. The Gaussian is the only kernel that keeps more enstrophy when the step is halved (0.911 → 0.925). The order
of the kernels matches result 4, but kernel and length are confounded here. On the Taylor–Green cell a longer kernel
grows more, so the Gaussian's shorter length does not explain its overshoot. With ν = 10⁻⁴ no kernel exceeds the
initial peak on the thick layer by t = 4π, although that run is above the Taylor–Green threshold of result 4 in both
measures (U h/ν ≈ 490, and |∇u|h²/ν ≈ 115 at the centre of the layers). So that threshold depends on the flow. The
paper's own Gaussian runs are periodic and viscous, and its obstacle runs use Matérn kernels.

## What this suggests for KSF

I think the kernel choice is, in effect, a choice of the order and strength of an implicit numerical viscosity, set by
smoothness, length scale, nugget and the CFL fraction together. In these tests, smoother kernels damp less (result 3) and grow more when
the velocity varies (results 4 and 8), and for the Gaussian a smaller time step does not reduce the growth per unit
time. For finer grids, it seems best to keep ℓ/h fixed or scale the nugget (result 5). I would like to take three questions further.
Do this growth or the boundaries cause the Gaussian artifacts reported in the paper? I think that needs the KSF solver itself,
with its obstacles and conjugate-gradient solves, and runs that vary kernel type and length separately. The paper's
CFL limit seems to be a separate question. In the shear layer a smaller time step makes the overshoot worse for every kernel,
the opposite of that limit, while on the Taylor–Green cell the growth per step of Matérn-5/2, the kernel of the
obstacle runs, is ten times larger at CFL 1 than at CFL 0.5. Is there a growth law in ∆t|∇u| and ν∆t/h² that
holds across flows? And can kernels be chosen from data inside the stable range?

## How to check

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python verify.py

`verify.py` re-derives results 1–3 and 5, and the measured numbers listed in PROBLEM.md Part D (part of result 4),
from the definitions in [PROBLEM.md](PROBLEM.md) (quoted from the paper), without using the code in `src/`. The rest
of results 4 and 6–8 come from the scripts in `src/` (`e3`–`e8`), each under ten minutes on a laptop. Tested with
Python 3.13.

## Scope and limits

Exact results hold for constant velocity on uniform periodic grids. The growth bound in result 4 holds for any
departure points, but it is loose and cannot certify stability for a deforming flow. The variable-velocity results are
measurements on one smooth flow at grids up to 40² and on the double shear layer at 128²; there are no obstacles, no
non-periodic boundaries, and the kernel systems are solved exactly rather than by the paper's preconditioned conjugate
gradients. The cylinder test's inflow speed is not stated in the paper; where it matters I take it to be 1, as in the
sphere test.

## Tools

Code written with Claude Code.

## References

Scholz, Bacho, Owhadi, *Kernelized Stable Fluids*, arXiv:2611.03263 (2026) · Owhadi, *Gaussian Process
Hydrodynamics*, arXiv:2209.10707 (2022) · Stam, *Stable Fluids*, SIGGRAPH 1999 · Buhmann, *Radial Basis Functions*
(2003) · Ferretti, J. Comput. Math. 28 (2010); Numer. Math. 124 (2013) · Ferretti, Mehrenberger, Math. Comp. 89
(2020) · Schaback, Adv. Comput. Math. 3 (1995) · Wendland, *Scattered Data Approximation* (2005) · Chen, Owhadi,
Stuart, arXiv:2005.11375 (2021) · Owhadi, Yoo, Kernel Flows, arXiv:1808.04475 · Shankar,
Wright, arXiv:1804.01609 · Minion, Brown, J. Comput. Phys. 138 (1997).
