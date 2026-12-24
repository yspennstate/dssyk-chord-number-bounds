"""The chord-number walk (J = 1): state psi_t = exp(-itH) delta_0 by Chebyshev expansion."""
import numpy as np
from scipy.special import jv
from scipy.integrate import solve_ivp


def chain(q, L):
    """off-diagonal entries b_1 .. b_{L-1}"""
    return np.sqrt((1 - q ** np.arange(1, L)) / (1 - q))


def psi(q, t, L=None):
    """state at time t; L is chosen from the velocity bound if not given"""
    s = 1 - q
    if L is None:
        L = int(2 / np.sqrt(s) * t + 120 + 12 * t ** 0.5)
    b = chain(q, L)
    R = 2 / np.sqrt(s)
    bb = b / R
    z = R * t
    K = int(z + 30 + 12 * z ** (1 / 3))
    c = jv(np.arange(K), z)
    v0 = np.zeros(L); v0[0] = 1.0

    def Hv(v):
        w = np.zeros(L)
        w[:-1] += bb * v[1:]
        w[1:] += bb * v[:-1]
        return w

    out = c[0] * v0.astype(complex)
    tm, tc = v0, Hv(v0)
    out += 2 * (-1j) * c[1] * tc
    ph = -1j
    for k in range(2, K):
        tm, tc = tc, 2 * Hv(tc) - tm
        ph *= -1j
        out += 2 * ph * c[k] * tc
    return out


def moments(q, t, L=None):
    p = psi(q, t, L)
    L = p.size
    n = np.arange(L)
    s = 1 - q
    b = chain(q, L)
    w = np.abs(p) ** 2
    nb = w @ n
    x = n - nb
    g = w @ q ** n
    Ap = np.zeros(L, complex)            # A = i(a - a^*)
    Ap[:-1] += 1j * b * p[1:]
    Ap[1:] -= 1j * b * p[:-1]
    m = np.vdot(p, Ap).real
    v = np.vdot(Ap, Ap).real - m * m
    return dict(n=nb, V=w @ x ** 2, k3=w @ x ** 3, g=g, m=m, v=v, D=v - g * g,
                norm=w.sum(), edge=w[-30:].sum())


def phi(sig, t):
    z = np.sqrt(sig) * np.asarray(t, float)
    return 2 / sig * (np.logaddexp(z, -z) - np.log(2))


def upper_X(q, ts):
    """X' = M, M' = 2 (sqrt(4/s^2 - M^2) - (1+q)/s), X(0)=M(0)=0"""
    s = 1 - q
    f = lambda t, y: [y[1], 2 * (np.sqrt(4 / s ** 2 - y[1] ** 2) - (1 + q) / s)]
    sol = solve_ivp(f, (0, max(ts)), [0, 0], t_eval=ts, rtol=1e-13, atol=1e-13, method="DOP853")
    return sol.y[0]


def one_loop(lam, tau):
    lc = np.logaddexp(tau, -tau) - np.log(2)
    return 2 / lam * lc + (tau * np.tanh(tau) - np.tanh(tau) ** 2) / 4
