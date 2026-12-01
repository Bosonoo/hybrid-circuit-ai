"""Moving the circuit forward in time.

exact_step is the model's own update. During one step the gates are held, so
the circuit is linear and its exact solution over the step is known in closed
form. The circuit's conductance matrix is symmetric, so the solution splits
into independent modes, each relaxing at its own rate:

    x = C^(1/2) v,   S = C^(-1/2) L C^(-1/2) = Q diag(lam) Q^T
    x(t + dt) = Q [ exp(-lam dt) Q^T x + dt * phi(-lam dt) Q^T C^(-1/2) r ]

where phi(z) = (e^z - 1) / z. The gates are then re-evaluated at the step's
midpoint and the step is redone, which keeps results independent of the step
size. Only numpy is needed.

euler_step is a cheap approximation used only inside training, where its
gradient is simple to write; every test runs on exact_step.
"""
from __future__ import annotations

import numpy as np


def _phi(z):
    small = np.abs(z) < 1e-8
    zs = np.where(small, 1.0, z)
    return np.where(small, 1.0 + 0.5 * z, np.expm1(zs) / zs)


def _modal_step(circ, p, v_gates, u, v, dt):
    """Exact solution over dt with the gates frozen at v_gates."""
    L, r = circ.laplacian_form(p, v_gates, u)        # (B,n,n), (B,n)
    C = circ.capacitance(p)
    s = 1.0 / np.sqrt(C)
    S = L * s[None, :, None] * s[None, None, :]
    lam, Q = np.linalg.eigh(S)
    lam = np.maximum(lam, 0.0)                      # symmetric positive semidefinite
    x = v / s
    y = np.einsum("bji,bj->bi", Q, x)
    f = np.einsum("bji,bj->bi", Q, r * s)
    y = np.exp(-lam * dt) * y + dt * _phi(-lam * dt) * f
    return np.einsum("bij,bj->bi", Q, y) * s


def exact_step(circ, p, v, u_mid, dt, midpoint_gates=True):
    """One exact step. u_mid is the command value at the step's midpoint."""
    v1 = _modal_step(circ, p, v, u_mid, v, dt)
    if midpoint_gates:
        v1 = _modal_step(circ, p, 0.5 * (v + v1), u_mid, v, dt)
    return v1


def euler_step(circ, p, v, u, dt):
    return v + dt * circ.f(p, v, u)


def simulate(circ, p, v0, streams, duration, dt, method="exact"):
    """Run the circuit.

    streams(t) -> (B, 2) command values at time t (a continuous function).
    Returns times (T+1,) and states (B, T+1, n).
    """
    steps = int(round(duration / dt))
    v = np.array(v0, dtype=float)
    out = np.empty((v.shape[0], steps + 1, v.shape[1]))
    out[:, 0] = v
    for s in range(steps):
        t = s * dt
        if method == "exact":
            v = exact_step(circ, p, v, streams(t + 0.5 * dt), dt)
        elif method == "exact_frozen":
            v = exact_step(circ, p, v, streams(t + 0.5 * dt), dt, midpoint_gates=False)
        elif method == "euler":
            v = euler_step(circ, p, v, streams(t), dt)
        else:
            raise ValueError(method)
        out[:, s + 1] = v
    return np.arange(steps + 1) * dt, out


def reference(circ, p, v0, streams, sample_times, rtol=1e-9, atol=1e-11):
    """The 'true' continuous trajectory, for checking the update.

    Uses SciPy's adaptive DOP853 solver when SciPy is installed; otherwise a
    classic 4th-order Runge-Kutta with 50-microsecond steps. Returns
    (B, len(sample_times), n).
    """
    v0 = np.atleast_2d(np.asarray(v0, dtype=float))
    try:
        from scipy.integrate import solve_ivp
    except ImportError:
        return _rk4_reference(circ, p, v0, streams, sample_times)
    results = []
    duration = float(sample_times[-1])
    for i in range(v0.shape[0]):
        def fun(t, y, i=i):
            u = streams(t)[i : i + 1]
            return circ.f(p, y[None, :], u)[0]

        sol = solve_ivp(fun, (0.0, duration), v0[i], method="DOP853",
                        t_eval=sample_times, rtol=rtol, atol=atol, max_step=0.005)
        if not sol.success:
            raise RuntimeError(sol.message)
        results.append(sol.y.T)
    return np.stack(results)


def reference_method():
    try:
        import scipy  # noqa: F401
        return "SciPy DOP853 (adaptive, rtol 1e-9)"
    except ImportError:
        return "RK4 with 50 us steps (SciPy not installed)"


def _rk4_reference(circ, p, v0, streams, sample_times, h=5e-5):
    v = v0.copy()
    out = np.empty((v.shape[0], len(sample_times), v.shape[1]))
    t = 0.0
    for k, ts in enumerate(sample_times):
        while t < ts - 1e-12:
            step = min(h, ts - t)
            k1 = circ.f(p, v, streams(t))
            k2 = circ.f(p, v + 0.5 * step * k1, streams(t + 0.5 * step))
            k3 = circ.f(p, v + 0.5 * step * k2, streams(t + 0.5 * step))
            k4 = circ.f(p, v + step * k3, streams(t + step))
            v = v + step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += step
        out[:, k] = v
    return out


def rest_state(circ, p, batch=1, settle=3.0, dt=0.005):
    """The state the circuit settles into with no commands."""
    v = np.zeros((batch, circ.topo.n))
    zero = lambda t: np.zeros((batch, 2))
    _, traj = simulate(circ, p, v, zero, settle, dt, method="exact")
    return traj[:, -1]
