"""
column_reliability.py - Probabilistic model of the flexural buckling of steel columns
====================================================================================
  * One continuous Perry-Robertson limit state for every slenderness (Eq. 2.4 / 2.6):
        g = theta_R * N_b(f_y, E, b, h, t_f, t_w, L, e0) - theta_E * (G + Q)
    with an explicit bow imperfection whose mean is calibrated to EN 1993-1-1
    (mu_e0 = alpha (lambda - 0.2) W_el,z / A).
  * Cross-section described by b, h, t_f, t_w (random) and the root radius r
    (nominal); A, I_z and W_el,z are derived from the dimensions.
  * Loads: permanent G and imposed Q (50-year maximum); each column is designed
    to EN 1993-1-1 at full utilisation (1.35 G_k + 1.5 Q_k = N_b,Rd).
    Target beta = 3.8 (EN 1990, RC2, 50 years).
  * Stochastic model after JCSS (2001) and Holicky (2009), see Table 1 of the paper.
  * FORM (SLSQP, multistart), closed-form Sobol' indices of the failure indicator
    (first order, total effect, second order; Papaioannou & Straub 2025) - exact
    for the linearised limit state; Monte Carlo pick-freeze estimators
    (Saltelli 2010 / Jansen 1999) with bootstrap intervals; importance sampling at
    the design point; crude Monte Carlo with Wilson intervals.
"""
import numpy as np
from scipy import stats, optimize
from scipy.stats import multivariate_normal as MVN

FYK, E_NOM = 355e6, 210e9
GAMMA_G, GAMMA_Q, GAMMA_M1 = 1.35, 1.50, 1.00
BETA_TARGET = 3.8

# Nominal dimensions (EN 10365 / ArcelorMittal catalogue), metres
SECTIONS = {
    'HEA 200': dict(h=190e-3, b=200e-3, tw=6.5e-3, tf=10.0e-3, r=18e-3,
                    alpha=0.49, curve='c'),   # h/b = 0.95 <= 1.2, z-z -> curve c (EN 1993-1-1 Tab. 6.2 / 8.2)
    'IPE 300': dict(h=300e-3, b=150e-3, tw=7.1e-3, tf=10.7e-3, r=15e-3,
                    alpha=0.34, curve='b'),   # h/b = 2.0 > 1.2, t_f <= 40 mm, z-z -> curve b
}

VARS = ['fy', 'E', 'b', 'h', 'tf', 'tw', 'L', 'e0', 'thR', 'G', 'Q', 'thE']
LABELS = {'fy': '$f_y$', 'E': '$E$', 'b': '$b$', 'h': '$h$', 'tf': '$t_f$', 'tw': '$t_w$',
          'L': '$L$', 'e0': '$e_0$', 'thR': r'$\theta_R$', 'G': '$G$', 'Q': '$Q$', 'thE': r'$\theta_E$'}
NV = len(VARS)

# Stochastic model: (distribution, mean definition, CoV)  - sources in Table 1 of the paper
COV = dict(fy=0.07, E=0.03, b=0.005, h=0.005, tf=0.035, tw=0.035, L=0.01,
           e0=0.30, thR=0.05, G=0.10, Q=0.35, thE=0.05)
DIST = dict(fy='LN', E='LN', b='N', h='N', tf='N', tw='N', L='N',
            e0='LN', thR='LN', G='N', Q='GU', thE='LN')
Q_MEAN_RATIO = 0.60          # mu_Q(50 yr) / Q_k, JCSS / Holicky (2009)


# ─────────────────────────── section properties ───────────────────────────
def section_props(b, h, tf, tw, r):
    """A, I_z (weak axis), W_el,z of a rolled I-section including root fillets."""
    hw = h - 2*tf
    Af = (1 - np.pi/4)*r**2                    # one fillet
    zf = tw/2 + (1 - 2/(3*(4 - np.pi)))*r       # fillet centroid from web axis (= tw/2 + 0.2234 r)
    A = 2*b*tf + hw*tw + 4*Af
    Iz = 2*tf*b**3/12 + hw*tw**3/12 + 4*(Af*zf**2 + 0.0075*r**4)
    return A, Iz, 2*Iz/b


def ec3_chi(lb, alpha):
    lb = np.asarray(lb, float)
    phi = 0.5*(1 + alpha*(lb - 0.2) + lb**2)
    chi = 1/(phi + np.sqrt(np.maximum(phi**2 - lb**2, 0)))
    return np.where(lb <= 0.2, 1.0, np.minimum(chi, 1.0))


def lnp(mu, cv):
    s = np.sqrt(np.log(1 + cv**2)); return np.log(mu) - 0.5*s**2, s


# ─────────────────────────── problem definition ───────────────────────────
class Column:
    """One column case: section, length, effective-length factor, load ratio."""

    def __init__(self, sec='HEA 200', L=4.0, k=1.0, chi_Q=0.5, load_factor=1.0,
                 e0_dist='LN', cov=None, fix=None, gamma_M1=GAMMA_M1, mean_over=None):
        self.secname = sec; self.S = SECTIONS[sec]; self.L = L; self.k = k
        self.chi_Q = chi_Q; self.e0_dist = e0_dist
        self.cov = dict(COV, **(cov or {}))
        self.fix = fix or {}                    # variables fixed at their mean (sensitivity checks)
        S = self.S
        self.A, self.Iz, self.Wel = section_props(S['b'], S['h'], S['tf'], S['tw'], S['r'])
        self.Ncr = np.pi**2*E_NOM*self.Iz/(k*L)**2
        self.lb = np.sqrt(self.A*FYK/self.Ncr)
        self.chi = float(ec3_chi(self.lb, S['alpha']))
        self.gM1 = gamma_M1
        self.NbRd = self.chi*self.A*FYK/gamma_M1
        self.mu_e0 = S['alpha']*max(self.lb - 0.2, 0)*self.Wel/self.A
        # Design at full utilisation: 1.35 G_k + 1.5 Q_k = N_b,Rd
        Nk = self.NbRd/(GAMMA_G*(1 - chi_Q) + GAMMA_Q*chi_Q)
        self.Gk, self.Qk = (1 - chi_Q)*Nk*load_factor, chi_Q*Nk*load_factor
        # Means
        sfy = np.sqrt(np.log(1 + self.cov['fy']**2))
        # JCSS PMC Part III, 3.02: E[fy] = fy,sp * alpha * exp(-u v) - C, alpha = 1 (flanges), u = -2, v = 0.07, C = 20 MPa
        self.mean = dict(fy=FYK*np.exp(2.0*self.cov['fy']) - 20e6,
                         E=E_NOM, b=S['b'], h=S['h'], tf=S['tf'], tw=S['tw'], L=L,
                         e0=self.mu_e0, thR=1.0, G=self.Gk, Q=Q_MEAN_RATIO*self.Qk, thE=1.0)
        self.mean.update(mean_over or {})

    # U -> X (vectorised, independent marginals)
    def u2x(self, U):
        U = np.atleast_2d(U); X = np.empty_like(U)
        for j, v in enumerate(VARS):
            m, cv = self.mean[v], self.cov[v]; u = U[:, j]
            if v in self.fix:
                X[:, j] = m; continue
            d = self.e0_dist if v == 'e0' else DIST[v]
            if m == 0:
                X[:, j] = 0.0
            elif d == 'LN':
                ml, sl = lnp(m, cv); X[:, j] = np.exp(ml + sl*u)
            elif d == 'N':
                X[:, j] = m + cv*m*u
            elif d == 'GU':
                beta_g = cv*m*np.sqrt(6)/np.pi; mu_g = m - 0.5772156649*beta_g
                p = np.clip(stats.norm.cdf(u), 1e-300, 1 - 1e-16)
                X[:, j] = mu_g - beta_g*np.log(-np.log(p))
            else:
                raise ValueError(d)
        if self.e0_dist == 'N':                 # normal e0 truncated at zero (physical)
            X[:, VARS.index('e0')] = np.maximum(X[:, VARS.index('e0')], 0)
        return X

    def resistance(self, X):
        fy, E, b, h, tf, tw, L, e0, thR = (X[:, i] for i in range(9))
        A, Iz, Wel = section_props(b, h, tf, tw, self.S['r'])
        Nc = np.pi**2*E*Iz/(self.k*L)**2
        eta = e0*A/Wel
        S = fy*A + (1 + eta)*Nc
        Nb = (S - np.sqrt(np.maximum(S**2 - 4*fy*A*Nc, 0)))/2
        return thR*Nb

    def g(self, X):
        return self.resistance(X) - X[:, 11]*(X[:, 9] + X[:, 10])

    def gU(self, U):
        return self.g(self.u2x(U))


# ─────────────────────────── FORM ───────────────────────────
def form(col, n_starts=6, seed=1):
    G = lambda u: col.gU(u)[0]
    scale = abs(G(np.zeros(NV)))
    rng = np.random.default_rng(seed); best = None
    for u0 in [np.zeros(NV)] + [rng.normal(0, 1.5, NV) for _ in range(n_starts - 1)]:
        r = optimize.minimize(lambda u: (0.5*u@u, u), u0, jac=True, method='SLSQP',
                              constraints=[{'type': 'eq', 'fun': lambda u: G(u)/scale}],
                              options={'ftol': 1e-14, 'maxiter': 2000})
        if abs(G(r.x))/scale < 1e-8 and (best is None or np.linalg.norm(r.x) < np.linalg.norm(best)):
            best = r.x
    if best is None:
        raise RuntimeError('FORM did not converge')
    u = best; h = 1e-6
    grad = np.array([(G(u + h*e) - G(u - h*e))/(2*h) for e in np.eye(NV)])
    alpha = -grad/np.linalg.norm(grad)
    beta = float(np.sign(G(np.zeros(NV)))*np.linalg.norm(u))
    return dict(beta=beta, alpha=alpha, u=u, pF=float(stats.norm.cdf(-beta)),
                gres=abs(G(u))/scale, x=col.u2x(u)[0])


# ─────────────────────── closed-form FORM Sobol' ───────────────────────
def _phi2(beta, rho):
    rho = float(np.clip(rho, 0.0, 1 - 1e-12))
    if rho < 1e-14:
        return stats.norm.cdf(-beta)**2
    return float(MVN.cdf([-beta, -beta], cov=[[1, rho], [rho, 1]]))


def sobol_form(beta, alpha):
    """Papaioannou & Straub (2025), single linearised limit state.
    S_i   = [Phi2(-b,-b; a_i^2)   - pF^2]/Var
    S_Ti  = 1 - [Phi2(-b,-b; 1-a_i^2) - pF^2]/Var
    S_ij (2nd order) = [Phi2(-b,-b; a_i^2+a_j^2) - pF^2]/Var - S_i - S_j"""
    pF = stats.norm.cdf(-beta); V = pF*(1 - pF); a2 = alpha**2; n = len(a2)
    Si = np.array([(_phi2(beta, a) - pF**2)/V for a in a2])
    ST = np.array([1 - (_phi2(beta, 1 - a) - pF**2)/V for a in a2])
    S2 = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            S2[i, j] = S2[j, i] = (_phi2(beta, a2[i] + a2[j]) - pF**2)/V - Si[i] - Si[j]
    return dict(Si=Si, ST=ST, S2=S2, pF=pF)


# ─────────────────────── simulation ───────────────────────
def wilson(k, n, z=1.96):
    p = k/n; d = 1 + z**2/n
    c = (p + z**2/(2*n))/d; hw = z*np.sqrt(p*(1 - p)/n + z**2/(4*n**2))/d
    return c - hw, c + hw


def crude_mc(col, N=2_000_000, seed=7, batch=500_000):
    rng = np.random.default_rng(seed); k = 0
    for s in range(0, N, batch):
        m = min(batch, N - s)
        k += int(np.sum(col.gU(rng.standard_normal((m, NV))) <= 0))
    pF = k/N; lo, hi = wilson(k, N)
    return dict(N=N, nf=k, pF=pF, lo=lo, hi=hi,
                beta=-stats.norm.ppf(pF) if 0 < pF < 1 else np.inf,
                beta_lo=-stats.norm.ppf(hi), beta_hi=-stats.norm.ppf(lo) if lo > 0 else np.inf,
                cov=np.sqrt((1 - pF)/(pF*N)) if pF > 0 else np.inf)


def importance_sampling(col, u_star, N=100_000, seed=11):
    """IS with sampling density N(u*, I) in standard normal space."""
    rng = np.random.default_rng(seed)
    U = u_star + rng.standard_normal((N, NV))
    I = (col.gU(U) <= 0).astype(float)
    logw = -U@u_star + 0.5*u_star@u_star          # phi(u)/phi(u-u*)
    w = I*np.exp(logw)
    pF = w.mean(); se = w.std(ddof=1)/np.sqrt(N)
    return dict(N=N, nf=int(I.sum()), pF=pF, cov=se/pF, lo=max(pF - 1.96*se, 1e-300), hi=pF + 1.96*se,
                beta=-stats.norm.ppf(pF), beta_lo=-stats.norm.ppf(pF + 1.96*se),
                beta_hi=-stats.norm.ppf(max(pF - 1.96*se, 1e-300)))


def sobol_mc(col, N=1_000_000, seed=42, n_boot=200, batch=250_000):
    """Pick-freeze estimators on the failure indicator of the NON-LINEAR model.
    C_j = B with column j taken from A.
      first order (Saltelli 2010): S_j  = mean(Z_A (Z_Cj - Z_B)) / V
      total       (Jansen 1999)  : ST_j = 0.5 mean((Z_B - Z_Cj)^2) / V
      group {i,j} closed index  : C_ij = B with columns i,j from A."""
    rng = np.random.default_rng(seed)
    UA = rng.standard_normal((N, NV)); UB = rng.standard_normal((N, NV))
    ev = lambda U: np.concatenate([(col.gU(U[s:s + batch]) <= 0) for s in range(0, len(U), batch)]).astype(np.int8)
    ZA, ZB = ev(UA), ev(UB)
    ZC = np.empty((NV, N), np.int8)
    for j in range(NV):
        UC = UB.copy(); UC[:, j] = UA[:, j]; ZC[j] = ev(UC)

    # Only rows with at least one failure contribute to the sums -> exact and cheap
    act = (ZA > 0) | (ZB > 0) | (ZC > 0).any(axis=0)
    za, zb, zc = ZA[act].astype(float), ZB[act].astype(float), ZC[:, act].astype(float)
    a = za*(zc - zb); t = 0.5*(zb - zc)**2

    def est(w, Nw):
        ma, mb = (w*za).sum()/Nw, (w*zb).sum()/Nw
        V = 0.5*(ma*(1 - ma) + mb*(1 - mb))
        return (a*w).sum(axis=1)/Nw/V, (t*w).sum(axis=1)/Nw/V, 0.5*(ma + mb)

    S, T, pF = est(np.ones(act.sum()), N)
    # Poisson bootstrap (weights ~ Poisson(1)); inactive rows only change the denominator
    Sb, Tb = [], []
    for _ in range(n_boot):
        w = rng.poisson(1.0, act.sum()).astype(float)
        Nw = w.sum() + rng.poisson(N - act.sum())
        s_, t_, _ = est(w, Nw); Sb.append(s_); Tb.append(t_)
    Sb, Tb = np.array(Sb), np.array(Tb)
    return dict(N=N, pF=pF, nf=int(ZA.sum() + ZB.sum()), S=S, ST=T,
                S_ci=np.percentile(Sb, [2.5, 97.5], axis=0), ST_ci=np.percentile(Tb, [2.5, 97.5], axis=0),
                n_eval=N*(NV + 2))


def sobol_mc_pairs(col, pairs, N=1_000_000, seed=43, batch=250_000):
    """Closed second-order group indices S_{ij}^c of the non-linear model (Saltelli), minus S_i, S_j."""
    rng = np.random.default_rng(seed)
    UA = rng.standard_normal((N, NV)); UB = rng.standard_normal((N, NV))
    ev = lambda U: np.concatenate([(col.gU(U[s:s + batch]) <= 0) for s in range(0, len(U), batch)]).astype(float)
    ZA, ZB = ev(UA), ev(UB); V = 0.5*(ZA.var() + ZB.var())
    single = {}
    for j in set(i for p in pairs for i in p):
        UC = UB.copy(); UC[:, j] = UA[:, j]; single[j] = np.mean(ZA*(ev(UC) - ZB))/V
    out = {}
    for (i, j) in pairs:
        UC = UB.copy(); UC[:, [i, j]] = UA[:, [i, j]]
        out[(i, j)] = np.mean(ZA*(ev(UC) - ZB))/V - single[i] - single[j]
    return out, single


def gamma_required(sec, L, k=1.0, target=BETA_TARGET, **kw):
    """Partial factor gamma_M1 giving beta_FORM = target for a fully utilised column."""
    f = lambda g: form(Column(sec, L, k, gamma_M1=g, **kw))['beta'] - target
    return optimize.brentq(f, 0.8, 1.6, xtol=1e-4)
