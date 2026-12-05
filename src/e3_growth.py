"""E3: growth of one KSF step when the velocity varies (2-D periodic, [0, 2pi)^2). Writes results/e3_growth.jsonl."""
import json, sys, time, numpy as np
sys.path.insert(0, 'src'); from ksfstep import *
OUT = 'results/e3_growth.jsonl'
done = set()
try:
    for line in open(OUT): r = json.loads(line); done.add(r['key'])
except FileNotFoundError: pass
def emit(rec):
    with open(OUT, 'a') as f: f.write(json.dumps(rec) + '\n')
def kernel_list(N):
    h = TWO_PI / N
    ks = [("bilinear", None), ("gauss_ksf_0.955h", 6.0 / N), ("gauss_1.5h", 1.5 * h)]
    for nu in (1.5, 2.5):
        for cells in (2, 5, 10):
            ks.append((f"matern{nu}_{cells}h", (nu, cells * h)))
    return ks
def step_matrix(name, par, N, xd, yd):
    if name == "bilinear": return step_matrix_bilinear(N, xd, yd)
    if name.startswith("gauss"):
        # KSF embedding Gaussian exp(-(1 - cos z)/l^2) per coordinate; for gauss_1.5h use l_emb = 1.5 h (physical width 1.5 cells)
        return step_matrix_separable(lambda k: coeffs_gauss_ksf_1d(par, k), N, xd, yd)
    nu, ell = par
    return step_matrix_matern(nu, ell, N, xd, yd)
def run(N, cfl, flow_name, kernels, power=False):
    flow = taylor_green if flow_name == "tg" else shear_flow
    h = TWO_PI / N
    xd, yd = departure_points(N, cfl * h, flow)
    for name, par in kernels:
        key = f"{flow_name}|N{N}|cfl{cfl}|{name}"
        if key in done: continue
        t0 = time.time()
        A = step_matrix(name, par, N, xd, yd)
        rho = spectral_radius(A)
        rec = {"key": key, "flow": flow_name, "N": N, "cfl": cfl, "dt_gradu": cfl * h, "kernel": name, "rho": rho,
               "rowsum_abs_max": float(np.max(np.abs(A).sum(axis=1))), "secs": round(time.time() - t0, 1)}
        if power: rec["rho_power"] = spectral_radius(A, method="power")
        emit(rec); done.add(key)
        print(key, f"rho={rho:.5f}", flush=True)
if __name__ == "__main__":
    # one chunk per call: python src/e3_growth.py FLOW N CFL [kernel names comma-separated | all] [power]
    flow_name, N, cfl = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    sel = sys.argv[4] if len(sys.argv) > 4 else "all"
    ks = kernel_list(N) if sel == "all" else [k for k in kernel_list(N) if k[0] in sel.split(",")]
    run(N, cfl, flow_name, ks, power=(len(sys.argv) > 5 and sys.argv[5] == "power"))
    print("chunk done", flow_name, N, cfl)
