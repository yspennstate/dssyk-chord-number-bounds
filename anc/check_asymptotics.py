"""Test of the small-lambda statements: errors divided by their claimed orders must stay bounded."""
import time
import numpy as np
from walk import moments, one_loop, upper_X

taus = [0.5, 1.0, 2.0, 4.0]
print("lam      tau   (n-formula)/lam  Var-tanh2/lam  (VarA-g2)/lam  Var-m2/4   lam*k3    (X-n)/lam   edge")
for lam in [0.2, 0.05, 0.0125, 0.003125, 0.001]:
    q = np.exp(-lam)
    X = upper_X(q, [tau / np.sqrt(lam) for tau in taus])
    for tau, x in zip(taus, X):
        t = tau / np.sqrt(lam)
        d = moments(q, t)
        print(f"{lam:<8} {tau:<4} {(d['n'] - one_loop(lam, tau)) / lam:12.5f} "
              f"{d['V'] - np.tanh(tau) ** 2 / lam:14.5f} {d['D'] / lam:13.5f} "
              f"{d['V'] - d['m'] ** 2 / 4:10.5f} {lam * d['k3']:9.5f} {(x - d['n']) / lam:10.5f}  {d['edge']:.0e}")
