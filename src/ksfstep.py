"""The advection step of Kernelized Stable Fluids (KSF) on periodic grids.

Definitions follow PROBLEM.md, Part B. All kernels are periodised and described by their Fourier coefficients
c(eta) > 0 on the dual lattice, normalised so that kernel(0) = sigma^2.
"""
import numpy as np
from scipy.special import ive

TWO_PI = 2 * np.pi


# ---------- kernels as Fourier coefficients (1-D wavenumber index k on a domain of length 2*pi) ----------

def coeffs_gauss_ksf_1d(ell, k):
    """KSF periodic Gaussian exp(-(1 - cos z)/ell^2) on [0, 2pi) (eq. B.4 per coordinate): e^{-1/ell^2} I_k(1/ell^2)."""
    return ive(np.abs(k), 1.0 / ell**2)


def coeffs_matern(nu, ell, kvec_sq, d):
    """Matern-nu spectral density on wavevectors with |k|^2 = kvec_sq (domain [0, 2pi)^d), unnormalised."""
    return (2.0 * nu / ell**2 + kvec_sq) ** (-(nu + d / 2.0))


# ---------- the transfer function (Theorem 1) ----------

def transfer_1d(coeff_fn, N, k, theta, eps=0.0, M=60):
    """T(k) for a 1-D periodic grid of N points on [0, 2pi); coeff_fn(array of integer wavenumbers) -> c.

    eps is the nugget added to K(X, X); the kernel must be normalised (sum of all c = kernel(0)).
    """
    m = np.arange(-M, M + 1)
    c = coeff_fn(k + m * N)
    return np.sum(c * np.exp(-2j * np.pi * m * theta)) / (c.sum() + eps / N)


def transfer_nd(coeff_fn, N, kvec, theta, eps=0.0, M=8):
    """T(k) on an N^d periodic grid; coeff_fn(array of wavevectors, shape (..., d)) -> c; theta a length-d vector."""
    d = len(kvec)
    grids = np.meshgrid(*([np.arange(-M, M + 1)] * d), indexing="ij")
    m = np.stack([g.ravel() for g in grids], axis=-1)
    c = coeff_fn(np.asarray(kvec)[None, :] + m * N)
    phase = np.exp(-2j * np.pi * (m @ np.asarray(theta, float)))
    return np.sum(c * phase) / (c.sum() + eps / N**d)


# ---------- dense implementation of one step (for checks) ----------

def kernel_values_1d(coeff_fn, dist, kmax):
    """kernel(dist) = sum_{|k| <= kmax} c_k e^{i k dist} (real part), for an array of offsets."""
    k = np.arange(-kmax, kmax + 1)
    c = coeff_fn(k)
    return np.real(np.exp(1j * np.multiply.outer(dist, k)) @ c)


def dense_step_1d(coeff_fn, N, shift, eps=0.0, kmax=None):
    """Matrix of one step: values at x_j - shift from the kernel interpolant of grid values (K + eps I)^{-1}."""
    kmax = kmax or 40 * N
    x = TWO_PI * np.arange(N) / N
    Kxx = kernel_values_1d(coeff_fn, (x[:, None] - x[None, :]).ravel(), kmax).reshape(N, N)
    y = x - shift
    Kyx = kernel_values_1d(coeff_fn, (y[:, None] - x[None, :]).ravel(), kmax).reshape(N, N)
    return Kyx @ np.linalg.inv(Kxx + eps * np.eye(N))


def mode_response(A, N, k):
    """<e_k, A e_k>/N for a 1-D N-point grid: the factor A applies to mode k (A must be circulant for this to be exact)."""
    x = TWO_PI * np.arange(N) / N
    v = np.exp(1j * k * x)
    return (np.conj(v) @ (A @ v)) / N


# ---------- variable velocity (2-D, [0, 2pi)^2) ----------

def taylor_green(x, y):
    return np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y)


def shear_flow(x, y):
    """A smooth periodic shear: u = (sin y, 0)."""
    return np.sin(y), 0.0 * x


def departure_points(N, dt, flow=taylor_green, nsub=200):
    """Exact (RK4, nsub substeps) backward characteristics from the N x N grid over time dt."""
    h = TWO_PI / N
    g = np.arange(N) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    x, y = X.ravel().copy(), Y.ravel().copy()
    s = -dt / nsub
    for _ in range(nsub):
        a1, b1 = flow(x, y)
        a2, b2 = flow(x + s * a1 / 2, y + s * b1 / 2)
        a3, b3 = flow(x + s * a2 / 2, y + s * b2 / 2)
        a4, b4 = flow(x + s * a3, y + s * b3)
        x = x + s * (a1 + 2 * a2 + 2 * a3 + a4) / 6
        y = y + s * (b1 + 2 * b2 + 2 * b3 + b4) / 6
    return x, y


def cardinal_1d(coeff_fn, N, eps=0.0, M=4, block=4096):
    """Periodic cardinal function of a 1-D kernel on N points: L(z) = sum_j a_j e^{ijz}, a_j = c_j/(N sum_m c_{j+mN} + eps).

    M aliases on each side (enough for the Gaussians used here, whose coefficients vanish far sooner); evaluated in
    blocks of `block` offsets so memory stays small."""
    js = np.arange(-M * N, M * N + 1)
    c = coeff_fn(js)
    S = np.zeros(N)
    np.add.at(S, js % N, c)
    a = c / (N * S[js % N] + eps)

    def L(z):
        z = np.asarray(z, float)
        flat = z.ravel()
        out = np.empty(flat.shape)
        for i in range(0, flat.size, block):
            out[i:i + block] = np.real(np.exp(1j * np.multiply.outer(flat[i:i + block], js)) @ a)
        return out.reshape(z.shape)
    return L


def step_matrix_separable(coeff_fn_1d, N, xd, yd, eps=0.0):
    """Step matrix for a product kernel k(x)k(y): rows = departure points, columns = grid (index ix*N + iy)."""
    h = TWO_PI / N
    g = np.arange(N) * h
    L = cardinal_1d(coeff_fn_1d, N, eps)
    Lx = L(xd[:, None] - g[None, :])
    Ly = L(yd[:, None] - g[None, :])
    return (Lx[:, :, None] * Ly[:, None, :]).reshape(len(xd), N * N)


def matern_periodic_values(nu, ell, d1, d2, nimg=None):
    """Periodised isotropic 2-D Matern (nu = 1/2, 3/2, 5/2) on [0, 2pi)^2 by summing images; kernel(0) ~ 1."""
    nimg = nimg if nimg is not None else int(np.ceil(12 * ell / TWO_PI)) + 1
    d1 = (d1 + np.pi) % TWO_PI - np.pi
    d2 = (d2 + np.pi) % TWO_PI - np.pi
    out = np.zeros(np.shape(d1))
    for n1 in range(-nimg, nimg + 1):
        for n2 in range(-nimg, nimg + 1):
            r = np.sqrt((d1 + n1 * TWO_PI) ** 2 + (d2 + n2 * TWO_PI) ** 2) * np.sqrt(2 * nu) / ell
            if nu == 0.5:
                out += np.exp(-r)
            elif nu == 1.5:
                out += (1 + r) * np.exp(-r)
            elif nu == 2.5:
                out += (1 + r + r**2 / 3) * np.exp(-r)
            else:
                raise ValueError(nu)
    return out


def _blocked_matern(nu, ell, px, py, X, Y, block=256):
    """Kernel matrix between points (px, py) and grid (X, Y), built in row blocks to bound memory."""
    out = np.empty((len(px), len(X)))
    for i in range(0, len(px), block):
        out[i:i + block] = matern_periodic_values(nu, ell, px[i:i + block, None] - X[None, :], py[i:i + block, None] - Y[None, :])
    return out


def step_matrix_matern(nu, ell, N, xd, yd, eps=0.0):
    h = TWO_PI / N
    g = np.arange(N) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    Kxx = _blocked_matern(nu, ell, X, Y, X, Y)
    if eps:
        Kxx[np.diag_indices_from(Kxx)] += eps
    Kyx = _blocked_matern(nu, ell, xd, yd, X, Y)
    return np.linalg.solve(Kxx.T, Kyx.T).T         # Kyx @ Kxx^{-1} without forming the inverse


def step_matrix_bilinear(N, xd, yd):
    h = TWO_PI / N
    A = np.zeros((N * N, N * N))
    fx, fy = (xd % TWO_PI) / h, (yd % TWO_PI) / h
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - i0, fy - j0
    rows = np.arange(N * N)
    for di, wx in ((0, 1 - tx), (1, tx)):
        for dj, wy in ((0, 1 - ty), (1, ty)):
            A[rows, ((i0 + di) % N) * N + (j0 + dj) % N] += wx * wy
    return A


def viscous_step_matrix(N, nu_dt_over_h2):
    """(I - nu dt Lap_h)^{-1} with the 5-point Laplacian on the periodic N x N grid (index ix*N + iy)."""
    k = TWO_PI * np.fft.fftfreq(N)
    lam = (4 * np.sin(k / 2) ** 2)[:, None] + (4 * np.sin(k / 2) ** 2)[None, :]
    F = np.fft.fft(np.eye(N), axis=0)
    F2 = np.kron(F, F)
    return np.real(np.linalg.solve(F2, np.diag(1.0 / (1 + nu_dt_over_h2 * lam.ravel())) @ F2))


def spectral_radius(A, method="eig", iters=4096, seed=0):
    if method == "eig":
        return float(np.max(np.abs(np.linalg.eigvals(A))))
    v = np.random.default_rng(seed).standard_normal(A.shape[0])
    P = np.linalg.matrix_power(A, 64)
    for _ in range(iters // 64):
        v = P @ v
        v /= np.linalg.norm(v)
    return float(np.linalg.norm(np.linalg.matrix_power(P, 8) @ v) ** (1 / 512))
