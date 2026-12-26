import numpy as np
from numpy.polynomial.hermite_e import hermegauss

# Model: effort e in E, output y = e + eps, eps~N(0,s^2); bonus B if y >= target; cost c(e)=k*e^2/2
# target_{t+1} = (1-rho)*target_t + rho*y_t ; T rounds; discount d
def solve(rho, B=20.0, k=1.0, s=2.0, T=20, d=0.95, E=np.arange(0,11,1.0), grid=np.linspace(-5,25,601), nq=25, linear=False):
    z, w = hermegauss(nq); w = w/w.sum()
    eps = s*z
    V = np.zeros((T+1, len(grid)))
    pol = np.zeros((T, len(grid)), dtype=int)
    from math import erf, sqrt
    from scipy.stats import norm
    cost = k*E**2/2
    for t in range(T-1, -1, -1):
        Q = np.zeros((len(E), len(grid)))
        for i, e in enumerate(E):
            p = 1 - norm.cdf((grid - e)/s)
            cont = np.zeros(len(grid))
            if t < T-1:
                for ej, wj in zip(eps, w):
                    nt = (1-rho)*grid + rho*(e+ej)
                    cont += wj*np.interp(nt, grid, V[t+1])
            Q[i] = (B*(e - grid) if linear else B*p) - cost[i] + d*cont
        pol[t] = Q.argmax(axis=0)
        V[t] = Q.max(axis=0)
    return grid, E, pol

def myopic_policy(B=20.0, k=1.0, s=2.0, E=np.arange(0,11,1.0), grid=np.linspace(-5,25,601)):
    from scipy.stats import norm
    cost = k*E**2/2
    Q = np.array([B*(1-norm.cdf((grid-e)/s)) - cost[i] for i, e in enumerate(E)])
    return Q.argmax(axis=0)

def simulate(rho, mode, n=4000, T=20, s=2.0, B=20.0, k=1.0, d=0.95, T0=5.0, seed=1):
    rng = np.random.default_rng(seed)
    grid, E, pol = solve(rho, B=B, k=k, s=s, T=T, d=d)
    myo = myopic_policy(B=B, k=k, s=s)
    tgt = np.full(n, T0)
    eff = np.zeros((n, T)); out = np.zeros((n, T)); tg = np.zeros((n, T)); hit = np.zeros((n, T))
    for t in range(T):
        idx = np.clip(np.searchsorted(grid, tgt), 0, len(grid)-1)
        a = (pol[t][idx] if mode == 'forward' else myo[idx])
        e = E[a]
        y = e + rng.normal(0, s, n)
        eff[:, t] = e; out[:, t] = y; tg[:, t] = tgt; hit[:, t] = (y >= tgt)
        tgt = (1-rho)*tgt + rho*y
    return eff, out, tg, hit

if __name__ == '__main__':
    import sys
    for rho in [0, 0.25, 0.5, 0.75, 1.0]:
        res = {}
        for mode in ['myopic', 'forward']:
            eff, out, tg, hit = simulate(rho, mode)
            res[mode] = (eff.mean(), out.mean(), tg[:, -1].mean(), hit.mean(), eff.mean(axis=0))
        print(f"rho={rho}: effort myopic {res['myopic'][0]:.2f} forward {res['forward'][0]:.2f} | output myopic {res['myopic'][1]:.2f} forward {res['forward'][1]:.2f} | final target myo {res['myopic'][2]:.2f} fwd {res['forward'][2]:.2f} | hit myo {res['myopic'][3]:.2f} fwd {res['forward'][3]:.2f}")
