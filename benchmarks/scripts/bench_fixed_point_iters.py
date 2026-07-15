"""Time 5 OSQP fixed-point iterations on the real quadcopter MPC QP.

Two implementations:
1. The repo's JAX loop (l2ws.algo_steps.k_steps_eval_osqp / k_steps_train_osqp),
   jitted end-to-end, dense LU factor as in opt_qp_solver.
2. The C OSQP solver (osqp python bindings), same matrices, sparse KKT,
   max_iter=5, no termination checks, scaling off, adaptive_rho off.
"""
import sys
import time
from functools import partial

import numpy as np
import scipy.sparse as sparse

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

import jax
import jax.numpy as jnp
import jax.scipy as jsp

from l2ws.algo_steps import k_steps_eval_osqp, k_steps_train_osqp
from l2ws.examples.quadcopter import quadcopter_dynamics
from l2ws.utils.mpc_utils import static_canon_mpc_osqp

# ---- problem construction: mirrors quadcopter.py opt_qp_solver exactly ----
T, nx, nu, dt = 10, 10, 4, 0.05
Q = np.diag([1.0, 1, 1, 0, 0, 0, 0, 0, 0, 0])
QT = 1.0 * Q
R = np.diag([1e-3] * nu)
x_max = np.array([1, 1, 1, 50, 50, 50, 1, 1, 1, 1.0])
x_min = -x_max
u_min = np.array([2.0, -6, -6, -6])
u_max = np.array([20.0, 6, 6, 6])
delta_u = np.array([20.0, 6, 6, 6])

x0 = jnp.zeros(nx).at[6].set(1.0)          # hover, unit quaternion
u0 = jnp.array([11.0, 0.0, 0.0, 0.0])
Ac = jax.jacobian(lambda x: quadcopter_dynamics(x, u0, 0))(x0)
Bc = jax.jacobian(lambda u: quadcopter_dynamics(x0, u, 0))(u0)
x_dot = quadcopter_dynamics(x0, u0, 0)
Ad = jnp.eye(nx) + Ac * dt
Bd = Bc * dt
cd = (x_dot - Ac @ x0 - Bc @ u0) * dt

ref = np.load(f"{REPO}/benchmarks/outputs/quadcopter/data_setup_outputs/"
              "2026-04-26/18-26-20/data_setup.npz")["ref_traj_tensor"][0][:T]

out = static_canon_mpc_osqp(np.asarray(ref), np.asarray(x0),
                            np.asarray(Ad), np.asarray(Bd), cd=np.asarray(cd),
                            T=T, nx=nx, nu=nu, x_min=x_min, x_max=x_max,
                            u_min=u_min, u_max=u_max, Q=Q, QT=QT, R=R,
                            delta_u=delta_u, u_prev=np.asarray(u0))
P, A = np.asarray(out["P"]), np.asarray(out["A"])
c, lb, ub = np.asarray(out["c"]), np.asarray(out["l"]), np.asarray(out["u"])
m, n = A.shape
print(f"QP dims: n={n}, m={m}, fixed-point dim n+2m={n + 2 * m}")

K = 5
REPS = 300


def med_us(times):
    return float(np.median(np.asarray(times)) * 1e6)


# ---------------------------- JAX ----------------------------
Pj, Aj = jnp.array(P), jnp.array(A)
q = jnp.concatenate([jnp.array(c), jnp.array(lb), jnp.array(ub)])
rho_vec = jnp.ones(m).at[jnp.array(lb == ub)].set(1000.0)
sigma = 1.0

t0 = time.perf_counter()
M = Pj + sigma * jnp.eye(n) + Aj.T @ jnp.diag(rho_vec) @ Aj
factor = jsp.linalg.lu_factor(M)
jax.block_until_ready(factor)
t_factor = time.perf_counter() - t0

z0 = jnp.zeros(n + m)

results = {}
for name, k in [("jax eval k=1", 1), (f"jax eval k={K}", K), ("jax eval k=50", 50)]:
    fn = jax.jit(lambda z, qq, k=k: k_steps_eval_osqp(
        k, z, qq, factor, Pj, Aj, rho_vec, sigma,
        supervised=False, z_star=None, jit=True)[0])
    jax.block_until_ready(fn(z0, q))  # compile
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(z0, q))
        ts.append(time.perf_counter() - t0)
    results[name] = med_us(ts)

fn_tr = jax.jit(lambda z, qq: k_steps_train_osqp(
    K, z, qq, factor, Aj, rho_vec, sigma,
    supervised=True, z_star=jnp.zeros(n + 2 * m), jit=True)[0])
jax.block_until_ready(fn_tr(z0, q))
ts = []
for _ in range(REPS):
    t0 = time.perf_counter()
    jax.block_until_ready(fn_tr(z0, q))
    ts.append(time.perf_counter() - t0)
results[f"jax train k={K}"] = med_us(ts)

# ---------------------------- C OSQP ----------------------------
import osqp

P_csc = sparse.csc_matrix(P)
A_csc = sparse.csc_matrix(A)
prob = osqp.OSQP()
prob.setup(P=P_csc, q=c, A=A_csc, l=lb, u=ub,
           max_iter=K, check_termination=0, scaling=0,
           adaptive_rho=False, rho=1.0, sigma=1.0, alpha=1.0,
           polish=False, verbose=False)
res = prob.solve()
setup_solve_times, wall_times = [], []
for _ in range(REPS):
    t0 = time.perf_counter()
    res = prob.solve()
    wall_times.append(time.perf_counter() - t0)
    setup_solve_times.append(res.info.solve_time)
results[f"C osqp k={K} (info.solve_time)"] = med_us(setup_solve_times)
results[f"C osqp k={K} (python wall)"] = med_us(wall_times)

# C setup (includes sparse KKT factorization)
setup_ts = []
for _ in range(20):
    p2 = osqp.OSQP()
    t0 = time.perf_counter()
    p2.setup(P=P_csc, q=c, A=A_csc, l=lb, u=ub,
             max_iter=K, check_termination=0, scaling=0,
             adaptive_rho=False, rho=1.0, sigma=1.0, alpha=1.0,
             polish=False, verbose=False)
    setup_ts.append(time.perf_counter() - t0)
results["C osqp setup+factor"] = med_us(setup_ts)

# C osqp k=500 for the cold-start-to-convergence reference point
prob500 = osqp.OSQP()
prob500.setup(P=P_csc, q=c, A=A_csc, l=lb, u=ub,
              max_iter=500, check_termination=0, scaling=0,
              adaptive_rho=False, rho=1.0, sigma=1.0, alpha=1.0,
              polish=False, verbose=False)
ts = []
for _ in range(50):
    r = prob500.solve()
    ts.append(r.info.solve_time)
results["C osqp k=500 (info.solve_time)"] = med_us(ts)

print(f"\njax dense LU factor time: {t_factor * 1e3:.2f} ms (first call, includes compile)")
print(f"\n{'benchmark':<38}{'median':>12}")
for k, v in results.items():
    print(f"{k:<38}{v:>10.1f} us")
per_iter = (results["jax eval k=50"] - results["jax eval k=1"]) / 49
print(f"\njax marginal cost per iteration: {per_iter:.1f} us")
