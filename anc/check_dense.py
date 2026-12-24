"""Independent numerical tests of the statements (J = 1): dense tridiagonal diagonalisation."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import solve_ivp


def evolve(b, ts):
    w, v = eigh_tridiagonal(np.zeros(len(b) + 1), b)
    return (v @ (np.exp(-1j * np.outer(w, ts)) * v[0][:, None])).T


def chain(q, L):
    return np.sqrt(-np.expm1(np.arange(1, L) * np.log(q)) / (1 - q))


def size(q, t):
    return int(2 / np.sqrt(1 - q) * t + 150 + 20 * t ** (1 / 3))


def lc(z):
    return np.logaddexp(z, -z) - np.log(2)


def stats(q, p, b):
    n = np.arange(p.size)
    w = np.abs(p) ** 2
    nb = w @ n
    x = n - nb
    g = w @ q ** n
    Ap = np.zeros(p.size, complex)
    Ap[:-1] += 1j * b * p[1:]
    Ap[1:] -= 1j * b * p[:-1]
    m = np.vdot(p, Ap).real
    return dict(n=nb, V=w @ x ** 2, k3=w @ x ** 3, g=g, m=m, VA=np.vdot(Ap, Ap).real - m * m,
                edge=w[-40:].sum(), w=w)


def inequalities():
    worst = {}

    def rec(k, v):
        worst[k] = min(worst.get(k, 1e9), v)

    maxVA = 0
    for q in (1e-6, .01, .1, .3, .5, .8, .95, .99):
        lam, s = -np.log(q), 1 - q
        ts = np.array([.05, .3, 1, 2, 4, 8, 16, 32.])
        L = size(q, ts[-1])
        b = chain(q, L)
        P = evolve(b, ts)
        X = solve_ivp(lambda t, y: [y[1], 2 * (np.sqrt(max(4 / s ** 2 - y[1] ** 2, 0)) - (1 + q) / s)],
                      (0, ts[-1]), [0, 0], t_eval=ts, rtol=1e-12, atol=1e-13, method="DOP853").y[0]
        for t, p, Xt in zip(ts, P, X):
            d = stats(q, p, b)
            assert d["edge"] < 1e-12, (q, t, d["edge"])
            tol = 1 + d["n"]
            lo = 2 / lam * lc(np.sqrt(lam) * t)
            hi = 2 / s * lc(np.sqrt(s) * t)
            cont = 2 / lam * lc(lam * t / np.sqrt(s))
            rec("lower", (d["n"] - lo) / tol)
            rec("X", (Xt - d["n"]) / tol)
            rec("upper", (hi - Xt) / tol)
            rec("cont", (cont - hi) / tol)
            qn = q ** d["n"]
            rec("g-qn", d["g"] - qn)
            rec("(1-s/l)(1-qn)-(g-qn)", (1 - s / lam) * (1 - qn) - (d["g"] - qn))
            n = np.arange(L)
            for D in (.1, .5, 1):
                e = d["w"] @ q ** (D * n)
                rec("twopoint low", e - qn ** D)
                rec("twopoint up", qn ** D + (lam / 2) ** D - e)
            rec("mlow", d["m"] ** 2 - 4 / lam * (1 - qn))
            rec("robertson", 4 * (1 - d["g"]) / s - (1 - d["g"]) ** 2 - d["m"] ** 2)
            rec("var low", (d["V"] - np.tanh(np.sqrt(lam) * t) ** 2 / lam) / (1 + d["V"]))
            rec("var up", (t * t * min(1 + lam / 3, 3) - d["V"]) / (1 + t * t))
            maxVA = max(maxVA, d["VA"])
    print("smallest slack (negative = violated):")
    for k, v in worst.items():
        print("   %-24s %.2e" % (k, v))
    print("max Var A over grid", maxVA)


def general_chains():
    rng = np.random.default_rng(1)
    bad_a = bad_b = 1e9
    ts = np.array([.2, 1, 3, 9.])
    for trial in range(40):
        al, be, c = rng.uniform(.1, 3), rng.uniform(.05, 1), rng.uniform(.3, 2)
        F = lambda x: c * np.minimum(be * x, 1 - np.exp(-al * x)) if trial % 2 else c * x / (1 + al * x)
        h = (lambda x: c * np.maximum(1 - al * x / 5, 0)) if trial % 2 else (lambda x: c * (1 + x) ** (-1.5 - al))
        L = 200
        ba = np.sqrt(F(np.arange(1, L, dtype=float)))
        bb = np.sqrt(np.cumsum(h(np.arange(L - 1, dtype=float))))
        xa = solve_ivp(lambda t, y: [2 * np.sqrt(F(max(y[0], 0)))], (0, 9), [1e-14], t_eval=ts, rtol=1e-10, atol=1e-13).y[0]
        yb = solve_ivp(lambda t, y: [y[1], 2 * h(y[0])], (0, 9), [0, 0], t_eval=ts, rtol=1e-10, atol=1e-13).y[0]
        for b, ref, kind in ((ba, xa, "a"), (bb, yb, "b")):
            P = evolve(b, ts)
            nb = (np.abs(P) ** 2) @ np.arange(L)
            assert (np.abs(P[:, -20:]) ** 2).sum() < 1e-10
            if kind == "a":
                bad_a = min(bad_a, np.min((ref - nb) / (1 + nb)))
            else:
                bad_b = min(bad_b, np.min((nb - ref) / (1 + nb)))
    print("general chains: smallest slack (a)", bad_a, "(b)", bad_b)


def correction():
    print("Theorem 5.1: sup over tau<=T of each remainder divided by its stated size")
    for T in (1.0, 3.0):
        for lam in (1., .3, .1, .03, .01, .003):
            q = np.exp(-lam)
            s = 1 - q
            taus = np.linspace(.05, T, 24)
            ts = taus / np.sqrt(lam)
            L = size(q, ts[-1])
            b = chain(q, L)
            P = evolve(b, ts)
            X = solve_ivp(lambda t, y: [y[1], 2 * (np.sqrt(4 / s ** 2 - y[1] ** 2) - (1 + q) / s)],
                          (0, ts[-1]), [0, 0], t_eval=ts, rtol=1e-13, atol=1e-13, method="DOP853").y[0]
            r = np.zeros(6)
            for tau, p, Xt in zip(taus, P, X):
                d = stats(q, p, b)
                th = np.tanh(tau)
                one = 2 / lam * lc(tau) + (tau * th - th ** 2) / 4
                r = np.maximum(r, [abs(d["n"] - one) / lam, abs(d["V"] - th ** 2 / lam), abs(d["k3"]) * lam,
                                   (Xt - d["n"]) / lam, abs(d["g"] - np.cosh(tau) ** -2) / lam,
                                   (d["VA"] - d["g"] ** 2) / lam])
            print("  T %g lam %-6g (i) %.4f (ii) %.4f (iii) %.4f (iv) %.4f (v) %.4f, %.4f" % ((T, lam) + tuple(r)))


def concentration_and_late():
    for q in (.8, .9, .95):
        lam = -np.log(q)
        t = 2 * lam ** -1.5
        b = chain(q, size(q, t))
        d = stats(q, evolve(b, [t])[0], b)
        print("Var(lambda n) at t=2 lam^-1.5, q", q, ":", lam ** 2 * d["V"], "edge", d["edge"])


if __name__ == "__main__":
    inequalities()
    general_chains()
    correction()
    concentration_and_late()
