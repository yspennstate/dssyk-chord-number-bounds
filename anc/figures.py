"""Figures for the paper, computed from the chord Hamiltonian with J = 1."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal

from walk import chain, moments, one_loop, phi, psi, upper_X

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "legend.frameon": False,
    "legend.fontsize": 8, "pdf.fonttype": 42,
})


def rho(q, th):
    z = np.exp(2j * th)
    P = np.ones_like(z)
    c = 1.0
    k = 0
    while True:
        P *= 1 - z * q ** k
        if k:
            c *= 1 - q ** k
        k += 1
        if q ** k < 1e-17:
            break
    return c * np.abs(P) ** 2 / (2 * np.pi)


def save(fig, name):
    fig.savefig(name, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


# 1: bounds ----------------------------------------------------------------
q = 0.2
lam, s = -np.log(q), 1 - q
ts = np.concatenate([np.linspace(0.02, 0.5, 25)[:-1], np.linspace(0.5, 8, 140)])
n = np.array([moments(q, t)["n"] for t in ts])
lower = phi(lam, ts)
upper = phi(s, ts)
X = upper_X(q, ts)
cont = 2 / lam * (np.logaddexp(lam * ts / np.sqrt(s), -lam * ts / np.sqrt(s)) - np.log(2))

fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
k = ts <= 4
a.plot(ts[k], cont[k], color="0.55", ls=(0, (1, 1)), label="continuum curve")
a.plot(ts[k], upper[k], color="#D55E00", ls="--", label=r"$\ell_{1-q}$")
a.plot(ts[k], n[k], color="k", label=r"$\langle n\rangle$")
a.plot(ts[k], lower[k], color="#0072B2", ls="-.", label=r"$\ell_{\lambda}$")
a.set_xlabel(r"$Jt$")
a.set_ylabel("chord number")
a.legend(loc="upper left")
m = ts >= 0.3
b.loglog(ts[m], (cont - n)[m], color="0.55", ls=(0, (1, 1)), label=r"continuum $-\langle n\rangle$")
b.loglog(ts[m], (n - lower)[m], color="#0072B2", ls="-.", label=r"$\langle n\rangle-\ell_{\lambda}$")
b.loglog(ts[m], (upper - n)[m], color="#D55E00", ls="--", label=r"$\ell_{1-q}-\langle n\rangle$")
b.loglog(ts[m], (X - n)[m], color="#009E73", label=r"$X-\langle n\rangle$")
b.set_xlabel(r"$Jt$")
b.set_ylim(1e-6, 20)
b.legend(loc="lower right")
fig.tight_layout()
save(fig, "fig_bounds.pdf")
print("fig1 min gaps", (n - lower).min(), (X - n).min(), (upper - X).min(), (cont - upper).min())

# 2: first correction -------------------------------------------------------
taus = np.linspace(0, 4, 81)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
for lam, col, ls in [(1.0, "#D55E00", "--"), (0.5, "#E69F00", "-."), (0.1, "#0072B2", ":"), (0.01, "#009E73", (0, (3, 1, 1, 1)))]:
    q = np.exp(-lam)
    d1, d2 = [0.0], [0.0]
    for tau in taus[1:]:
        mm = moments(q, tau / np.sqrt(lam))
        lc = np.logaddexp(tau, -tau) - np.log(2)
        d1.append(mm["n"] - 2 * lc / lam)
        d2.append(mm["V"] - np.tanh(tau) ** 2 / lam)
    a.plot(taus, d1, color=col, ls=ls, label=rf"$\lambda={lam:g}$")
    b.plot(taus, d2, color=col, ls=ls, label=rf"$\lambda={lam:g}$")
    print("fig2 lam", lam, "d1 end", d1[-1], "d2 end", d2[-1])
a.plot(taus, (taus * np.tanh(taus) - np.tanh(taus) ** 2) / 4, color="k", lw=0.8, label="limit")
a.set_xlabel(r"$\tau$")
a.set_ylabel(r"$\langle n\rangle-(2/\lambda)\log\cosh\tau$")
b.set_xlabel(r"$\tau$")
b.set_ylabel(r"$\mathrm{Var}\,n-\tanh^2\tau/\lambda$")
a.legend(loc="upper left")
fig.tight_layout()
save(fig, "fig_correction.pdf")

# 3: late times and finite chain -------------------------------------------
fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.3, 2.2))
q, t = 0.5, 200.0
vmax = 2 / np.sqrt(1 - q)
p = np.abs(psi(q, t)) ** 2
x = np.arange(p.size) / t
a.plot(x, np.cumsum(p), color="#0072B2", label=rf"$t={t:g}$")
v = np.linspace(0, vmax, 400)
th = np.linspace(0, np.pi / 2, 4001)
r = rho(q, th)
F = 2 * np.concatenate([[0], np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(th))])
a.plot(v, np.interp(np.arcsin(v / vmax), th, F), color="k", ls="--", label="limit")
a.set_xlim(0, 1.08 * vmax)
a.set_xlabel(r"$v$")
a.set_ylabel(r"$\mathbb{P}(n(t)\leq vt)$")
a.legend(loc="upper left")


def vq_Cq(q):
    ms = np.arange(1, 80)
    am = q ** (ms * (ms - 1) / 2) * (1 + q ** ms)
    v = 4 / (np.pi * np.sqrt(1 - q)) * (1 + np.sum((-1.0) ** (ms + 1) * am / (4 * ms ** 2 - 1)))
    C = 1 + np.sum((-1.0) ** (ms - 1) * q ** (ms * (ms + 1) / 2) * (1 + q ** ms) / (1 - q ** ms))
    return v, C


ts = np.linspace(0, 30, 121)
for q, col, ls in [(0.3, "#0072B2", "-"), (0.6, "#E69F00", "-."), (0.8, "#D55E00", "--")]:
    vq, Cq = vq_Cq(q)
    off = [0.0] + [vq * t - moments(q, t)["n"] for t in ts[1:]]
    b.plot(ts, off, color=col, ls=ls, label=rf"$q={q:g}$")
    b.axhline(Cq, color=col, lw=0.5)
    print("fig3 q", q, "v", vq, "C", Cq, "off at end", off[-1])
b.set_xlabel(r"$Jt$")
b.set_ylabel(r"$v_qt-\langle n\rangle$")
b.set_ylim(0, 11)
b.legend(loc="upper right", fontsize=7)

q = 0.5
vq, _ = vq_Cq(q)
th = np.linspace(0, np.pi, 20001)
r = rho(q, th)
nu = vmax * np.sin(th)
ss = np.linspace(0, 3, 241)
tri = lambda y: np.abs(y - 2 * np.round(y / 2))
lim = [np.trapezoid(tri(s * nu) * r, th) for s in ss]
c.plot(ss, lim, color="k", ls="--", label=r"$L\to\infty$")
for L, col in [(30, "#D55E00"), (200, "#0072B2")]:
    ev, U = eigh_tridiagonal(np.zeros(L), chain(q, L))
    y = np.arange(L) / L
    mean = [y @ np.abs(U @ (np.exp(-1j * ev * s * L) * U[0])) ** 2 for s in ss]
    c.plot(ss, mean, color=col, lw=0.9, label=rf"$L={L}$")
    print("fig3 chain L", L, "max gap", np.max(np.abs(np.array(mean) - np.array(lim))))
c.set_xlabel(r"$s_0=t/L$")
c.set_ylabel(r"$\langle n_L(s_0L)\rangle/L$")
c.set_ylim(0, 1.45)
c.legend(loc="upper center", fontsize=7, ncol=2, columnspacing=0.8)
fig.tight_layout(w_pad=0.8)
save(fig, "fig_late.pdf")
