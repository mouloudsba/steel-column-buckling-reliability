"""
run_reliability.py - all reliability and sensitivity results of the paper
(Tables 1-5, data of Figures 2-6, 9, 10 and S1).
Writes results/results.pkl (read by make_figures.py) and results/tables_reliability.txt.
Run time: about 15 min on a laptop (Monte Carlo runs with up to 4e6 samples).
"""
import pickle, time, sys
import numpy as np
from scipy import stats, optimize
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
from column_reliability import *

np.seterr(over='ignore', invalid='ignore')
R = {}; T0 = time.time()
log = open(RES / 'tables_reliability.txt', 'w')
def out(s=''):
    print(s); log.write(s + '\n'); log.flush()

def full(col, n_is=100_000, n_mc=2_000_000, mc=True):
    f = form(col); sf = sobol_form(f['beta'], f['alpha'])
    d = dict(lb=col.lb, chi=col.chi, NbRd=col.NbRd, Gk=col.Gk, Qk=col.Qk, mu_e0=col.mu_e0,
             A=col.A, Iz=col.Iz, Wel=col.Wel, mean=dict(col.mean), **f, **{k: sf[k] for k in ('Si', 'ST', 'S2')})
    d['IS'] = importance_sampling(col, f['u'], N=n_is)
    if mc and f['beta'] < 3.9:
        d['MC'] = crude_mc(col, N=n_mc)
    return d

# ───────── 1. Stochastic model (Table 1) ─────────
c0 = Column('HEA 200', 4.0)
out('='*90); out('TABLE 1 — Stochastic model (HEA 200, L = 4 m, k = 1, chi_Q = 0.5)'); out('='*90)
for v in VARS:
    d = c0.e0_dist if v == 'e0' else DIST[v]
    out(f'  {v:>4}  {d:>3}  mean = {c0.mean[v]:.6g}   CoV = {c0.cov[v]:.3f}')
out(f'  A = {c0.A*1e4:.2f} cm2  Iz = {c0.Iz*1e8:.1f} cm4  Wel,z = {c0.Wel*1e6:.1f} cm3  '
    f'lambda = {c0.lb:.3f}  chi(c) = {c0.chi:.4f}  Nb,Rd = {c0.NbRd/1e3:.1f} kN')
out(f'  Gk = {c0.Gk/1e3:.1f} kN  Qk = {c0.Qk/1e3:.1f} kN  N_Ed = {(1.35*c0.Gk+1.5*c0.Qk)/1e3:.1f} kN  mu_e0 = {c0.mu_e0*1e3:.2f} mm')
# derived-property statistics (natural correlation)
X = c0.u2x(np.random.default_rng(0).standard_normal((400_000, NV)))
A_, I_, W_ = section_props(X[:, 2], X[:, 3], X[:, 4], X[:, 5], c0.S['r'])
R['derived'] = dict(cov_A=A_.std()/A_.mean(), cov_I=I_.std()/I_.mean(), cov_W=W_.std()/W_.mean(),
                    rho_AI=np.corrcoef(A_, I_)[0, 1], rho_AW=np.corrcoef(A_, W_)[0, 1], rho_IW=np.corrcoef(I_, W_)[0, 1])
out('  derived: ' + '  '.join(f'{k}={v:.3f}' for k, v in R['derived'].items()))

# ───────── 2. Base case (Table 2) ─────────
out('\n' + '='*90); out('TABLE 2 — Base case HEA 200, L = 4 m, k = 1'); out('='*90)
b = full(c0, n_mc=4_000_000)
b['SMC'] = sobol_mc(c0, N=2_000_000, n_boot=200)
pairs_top = sorted([(i, j) for i in range(NV) for j in range(i+1, NV)], key=lambda p: -b['S2'][p])[:6]
b['pairs_top'] = pairs_top
b['S2MC'], _ = sobol_mc_pairs(c0, pairs_top[:4], N=2_000_000)
R['base'] = b
out(f"  beta_FORM = {b['beta']:.3f}   pF_FORM = {b['pF']:.3e}")
out(f"  IS  : N = {b['IS']['N']}, pF = {b['IS']['pF']:.3e} (CoV {b['IS']['cov']:.3f}), beta = {b['IS']['beta']:.3f} [{b['IS']['beta_lo']:.3f}, {b['IS']['beta_hi']:.3f}]")
m = b['MC']; out(f"  MC  : N = {m['N']}, n_f = {m['nf']}, pF = {m['pF']:.3e} [{m['lo']:.3e}, {m['hi']:.3e}] (Wilson 95 %), beta = {m['beta']:.3f} [{m['beta_lo']:.3f}, {m['beta_hi']:.3f}]")
s = b['SMC']; out(f"  Sobol MC: N = {s['N']} per matrix, {s['n_eval']:.2e} model evaluations, failures in A,B = {s['nf']}")
out(f"  {'var':>4} {'a^2':>7} {'S FORM':>8} {'S MC [95% CI]':>24} {'ST FORM':>8} {'ST MC [95% CI]':>24} {'D=ST-S':>7}")
for i, v in enumerate(VARS):
    out(f"  {v:>4} {b['alpha'][i]**2:7.4f} {b['Si'][i]:8.4f} {s['S'][i]:8.4f} [{s['S_ci'][0,i]:6.4f},{s['S_ci'][1,i]:6.4f}] "
        f"{b['ST'][i]:8.4f} {s['ST'][i]:8.4f} [{s['ST_ci'][0,i]:6.4f},{s['ST_ci'][1,i]:6.4f}] {b['ST'][i]-b['Si'][i]:7.4f}")
out(f"  {'SUM':>4} {np.sum(b['alpha']**2):7.4f} {b['Si'].sum():8.4f} {s['S'].sum():8.4f} {'':>17} {b['ST'].sum():8.4f} {s['ST'].sum():8.4f}")
out('  Second-order (pair) indices S_ij: FORM closed form | MC')
for p in pairs_top:
    mc = b['S2MC'].get(p, np.nan)
    out(f"    ({VARS[p[0]]},{VARS[p[1]]}): {b['S2'][p]:.4f} | {mc:.4f}")
out(f"  Sum of all pair indices (FORM) = {np.triu(b['S2'],1).sum():.4f}; 1 - sum S_i - sum S_ij = {1-b['Si'].sum()-np.triu(b['S2'],1).sum():.4f}")
print(f'[{time.time()-T0:.0f}s]')

# ───────── 3. Moderate-beta case: linearised vs non-linear ─────────
out('\n' + '='*90); out('TABLE 3 — FORM (linearised) vs MC (non-linear) at moderate beta (~2.5)'); out('='*90)
lf = optimize.brentq(lambda x: form(Column('HEA 200', 4.0, load_factor=x))['beta'] - 2.5, 1.0, 2.0, xtol=1e-4)
cm = Column('HEA 200', 4.0, load_factor=lf)
mo = full(cm, n_mc=2_000_000)
mo['SMC'] = sobol_mc(cm, N=1_000_000, n_boot=200)
mo['lf'] = lf
mo['S2MC'], _ = sobol_mc_pairs(cm, pairs_top[:4], N=1_000_000)
R['moderate'] = mo
out(f"  load factor = {lf:.4f} (column overloaded), beta_FORM = {mo['beta']:.3f}, beta_MC = {mo['MC']['beta']:.3f} [{mo['MC']['beta_lo']:.3f},{mo['MC']['beta_hi']:.3f}], beta_IS = {mo['IS']['beta']:.3f}")
s = mo['SMC']
out(f"  {'var':>4} {'a^2':>7} {'S FORM':>8} {'S MC [95% CI]':>24} {'ST FORM':>8} {'ST MC [95% CI]':>24} {'|dST|':>7}")
for i, v in enumerate(VARS):
    out(f"  {v:>4} {mo['alpha'][i]**2:7.4f} {mo['Si'][i]:8.4f} {s['S'][i]:8.4f} [{s['S_ci'][0,i]:6.4f},{s['S_ci'][1,i]:6.4f}] "
        f"{mo['ST'][i]:8.4f} {s['ST'][i]:8.4f} [{s['ST_ci'][0,i]:6.4f},{s['ST_ci'][1,i]:6.4f}] {abs(mo['ST'][i]-s['ST'][i]):7.4f}")
out(f"  {'SUM':>4} {'':>7} {mo['Si'].sum():8.4f} {s['S'].sum():8.4f} {'':>17} {mo['ST'].sum():8.4f} {s['ST'].sum():8.4f}")
out(f"  max |ST_FORM - ST_MC| = {np.max(np.abs(mo['ST']-s['ST'])):.4f};  max |S_FORM - S_MC| = {np.max(np.abs(mo['Si']-s['S'])):.4f}")
for p in pairs_top[:4]:
    out(f"    pair ({VARS[p[0]]},{VARS[p[1]]}): FORM {mo['S2'][p]:.4f} | MC {mo['S2MC'][p]:.4f}")
print(f'[{time.time()-T0:.0f}s]')

# ───────── 4. Boundary conditions (Table 4) ─────────
out('\n' + '='*90); out('TABLE 4 — Boundary conditions, L = 4 m, each column designed to EC3 (N_Ed = N_b,Rd)'); out('='*90)
R['bc'] = []
out(f"  {'BC':<14}{'k':>4}{'lam':>7}{'chi':>7}{'NbRd':>8}{'b_FORM':>8}{'b_IS [95%]':>20}{'b_MC [95%]':>20}{'nf':>6}{'pF_FORM':>11}{'gM1,req':>8}")
for lbl, k in [('Fixed-Fixed', 0.5), ('Fixed-Pinned', 0.7), ('Pinned-Pinned', 1.0), ('Fixed-Free', 2.0)]:
    c = Column('HEA 200', 4.0, k=k); d = full(c); d['label'] = lbl; d['k'] = k
    d['g_req'] = gamma_required('HEA 200', 4.0, k)
    R['bc'].append(d); I, M = d['IS'], d.get('MC')
    mcs = f"{M['beta']:.3f} [{M['beta_lo']:.3f},{M['beta_hi']:.3f}]" if M else '—'
    out(f"  {lbl:<14}{k:4.1f}{c.lb:7.3f}{c.chi:7.4f}{c.NbRd/1e3:8.1f}{d['beta']:8.3f}  {I['beta']:.3f} [{I['beta_lo']:.3f},{I['beta_hi']:.3f}]  {mcs:>18}{(M['nf'] if M else 0):6d}{d['pF']:11.3e}{d['g_req']:8.3f}")
print(f'[{time.time()-T0:.0f}s]')

# ───────── 5. Slenderness sweep, both sections ─────────
out('\n' + '='*90); out('SLENDERNESS SWEEP (k = 1, designed columns) — Figures 5 and 9'); out('='*90)
R['sweep'] = {}
for sec, Ls in [('HEA 200', np.r_[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0]),
                ('IPE 300', np.r_[0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0])]:
    rows = []
    out(f'  {sec}:  {"L":>5}{"lam":>7}{"b_FORM":>8}{"b_IS":>8}{"gM1req":>8}  ' + ' '.join(f'ST_{v:<4}' for v in ['fy', 'tf', 'b', 'L', 'e0', 'thR', 'Q']))
    for L in Ls:
        c = Column(sec, L); d = full(c, n_is=50_000, mc=False); d['L'] = L
        d['g_req'] = gamma_required(sec, L)
        rows.append(d)
        out(f'  {"":8}{L:5.2f}{c.lb:7.3f}{d["beta"]:8.3f}{d["IS"]["beta"]:8.3f}{d["g_req"]:8.3f}  ' +
            ' '.join(f'{d["ST"][VARS.index(v)]:7.3f}' for v in ['fy', 'tf', 'b', 'L', 'e0', 'thR', 'Q']))
    R['sweep'][sec] = rows
print(f'[{time.time()-T0:.0f}s]')

# ───────── 6. HEA vs IPE at L = 4 m (with MC Sobol for IPE) ─────────
ci = Column('IPE 300', 4.0); ipe = full(ci); ipe['SMC'] = sobol_mc(ci, N=2_000_000, n_boot=200)
R['ipe'] = ipe
out('\n' + '='*90); out('HEA 200 vs IPE 300, L = 4 m — Section 6, Figure 6'); out('='*90)
out(f"  IPE 300: lambda = {ci.lb:.3f} chi(b) = {ci.chi:.4f} Nb,Rd = {ci.NbRd/1e3:.1f} kN mu_e0 = {ci.mu_e0*1e3:.2f} mm beta_FORM = {ipe['beta']:.3f} beta_IS = {ipe['IS']['beta']:.3f} beta_MC = {ipe['MC']['beta']:.3f}")
out(f"  {'var':>4} {'a2 HEA':>8} {'a2 IPE':>8} {'ST HEA':>8} {'ST IPE':>8} {'ST IPE MC':>10}")
for i, v in enumerate(VARS):
    out(f"  {v:>4} {b['alpha'][i]**2:8.4f} {ipe['alpha'][i]**2:8.4f} {b['ST'][i]:8.4f} {ipe['ST'][i]:8.4f} {ipe['SMC']['ST'][i]:10.4f}")

# ───────── 7. e0 distribution robustness ─────────
out('\n' + '='*90); out('ROBUSTNESS — distribution of e0 (same mean and CoV) — Section 7.3, Figure 10'); out('='*90)
R['e0dist'] = {}
for dname in ['LN', 'N', 'GU']:
    c = Column('HEA 200', 4.0, e0_dist=dname); d = full(c, n_mc=4_000_000); R['e0dist'][dname] = d
    out(f"  {dname:>3}: beta_FORM = {d['beta']:.3f}  beta_IS = {d['IS']['beta']:.3f}  beta_MC = {d['MC']['beta']:.3f} [{d['MC']['beta_lo']:.3f},{d['MC']['beta_hi']:.3f}]  "
        f"a2_e0 = {d['alpha'][7]**2:.4f}  ST_e0 = {d['ST'][7]:.4f}  ST_Q = {d['ST'][10]:.4f}")

# ───────── 8. Load ratio and model-assumption sensitivity of beta ─────────
out('\n' + '='*90); out('BETA vs LOAD RATIO chi_Q = Q_k/(G_k+Q_k), L = 4 m — Figure S1'); out('='*90)
R['chiQ'] = {}
for sec in SECTIONS:
    R['chiQ'][sec] = [(x, form(Column(sec, 4.0, chi_Q=x))['beta']) for x in np.linspace(0, 1, 11)]
    out(f'  {sec}: ' + '  '.join(f'{x:.1f}:{bb:.2f}' for x, bb in R['chiQ'][sec]))

out('\n' + '='*90); out('TABLE 5 — BETA SENSITIVITY TO MODELLING ASSUMPTIONS (HEA 200, L = 4 m)'); out('='*90)
cases = [('Reference model', {}),
         ('mu_thetaR = 1.05', dict(mean_over={'thR': 1.05})),
         ('mu_thetaR = 1.10', dict(mean_over={'thR': 1.10})),
         ('mu_e0 = 0.5 x EC3 equivalent', dict(mean_over={'e0': 0.5*c0.mu_e0})),
         ('CoV e0 = 0.15', dict(cov={'e0': 0.15})),
         ('CoV thetaE = 0.10', dict(cov={'thE': 0.10})),
         ('CoV fy = 0.05', dict(cov={'fy': 0.05})),
         ('mu_fy = f_yk (no bias)', dict(mean_over={'fy': FYK})),
         ('CoV L = 0.05', dict(cov={'L': 0.05}))]
R['assump'] = []
for lbl, kw in cases:
    bb = form(Column('HEA 200', 4.0, **kw))['beta']; R['assump'].append((lbl, bb))
    out(f'  {lbl:<34} beta = {bb:.3f}')

pickle.dump(R, open(RES / 'results.pkl', 'wb'))
out(f'\nDone in {time.time()-T0:.0f} s')
