"""
make_figures.py - Figures 1-10, S1 and S2 of the paper (SVG + PNG 300 dpi).
Reads results/results.pkl (run_reliability.py) and results/gmnia_results.pkl (run_gmnia.py).
"""
import pickle, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
from column_reliability import VARS, LABELS, Column, COV, DIST, BETA_TARGET, ec3_chi, lnp

OUT = FIG
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'font.size': 8.5, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.grid': True, 'grid.alpha': 0.25,
                     'grid.linewidth': 0.4, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.7, 'lines.linewidth': 1.3, 'lines.markersize': 4,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04, 'mathtext.fontset': 'stix'})
P = dict(blue='#0072B2', orange='#E69F00', green='#009E73', red='#D55E00', purple='#CC79A7',
         cyan='#56B4E9', yellow='#F0E442', black='#000000', grey='#7f7f7f')
W1, W2 = 84/25.4, 174/25.4
R = pickle.load(open(RES / 'results.pkl', 'rb'))
LAB = [LABELS[v] for v in VARS]
# Variables shown in the slenderness plots (fixed colour per variable)
VC = {'Q': P['blue'], 'e0': P['orange'], 'fy': P['red'], 'thR': P['purple'],
      'tf': P['green'], 'b': P['cyan'], 'L': P['black'], 'E': P['grey']}


def save(fig, name):
    fig.savefig(OUT/f'{name}.svg'); fig.savefig(OUT/f'{name}.png', dpi=300); plt.close(fig)
    print('  ->', name)


def target(ax):
    ax.axhline(BETA_TARGET, color='k', ls='--', lw=0.9, label=r'$\beta_t=3.8$ (RC2, 50 yr)')


# ───────── Fig 2 — distributions ─────────
c0 = Column('HEA 200', 4.0)
UNIT = dict(fy=(1e6, 'MPa'), E=(1e9, 'GPa'), b=(1e-3, 'mm'), h=(1e-3, 'mm'), tf=(1e-3, 'mm'), tw=(1e-3, 'mm'),
            L=(1, 'm'), e0=(1e-3, 'mm'), thR=(1, '–'), G=(1e3, 'kN'), Q=(1e3, 'kN'), thE=(1, '–'))
DN = dict(LN='Lognormal', N='Normal', GU='Gumbel')
fig, axs = plt.subplots(3, 4, figsize=(W2, W2*0.62)); axs = axs.ravel()
u = np.linspace(-4.5, 4.5, 600)
for j, v in enumerate(VARS):
    U = np.zeros((len(u), len(VARS))); U[:, j] = u
    x = c0.u2x(U)[:, j]; pdf = stats.norm.pdf(u)/np.gradient(x, u)
    s, un = UNIT[v]; ax = axs[j]
    ax.fill_between(x/s, pdf*s, color=P['blue'], alpha=0.18, lw=0); ax.plot(x/s, pdf*s, color=P['blue'], lw=1.0)
    ax.axvline(c0.mean[v]/s, color='k', ls='--', lw=0.6)
    ax.set_title(f'{LABELS[v]} [{un}] — {DN[DIST[v]]}, CoV {c0.cov[v]:.3g}', fontsize=7)
    ax.set_yticks([]); ax.tick_params(labelsize=6.5); ax.grid(False)
fig.tight_layout(); save(fig, 'fig02_distributions')

# ───────── Fig 3 — base-case indices FORM vs MC ─────────
b = R['base']; s = b['SMC']; x = np.arange(len(VARS)); w = 0.27
fig, axs = plt.subplots(1, 3, figsize=(W2, W2*0.36), gridspec_kw=dict(width_ratios=[1, 1, 0.75]))
ax = axs[0]
ax.bar(x - w, b['alpha']**2, w, color=P['green'], label=r'$\alpha_i^2$')
ax.bar(x, b['Si'], w, color=P['blue'], label='$S_{F,i}$ FORM (closed form)')
ax.bar(x + w, s['S'], w, color=P['grey'], label='$S_{F,i}$ MC (95 % CI)',
       yerr=np.abs(s['S_ci'] - s['S']), error_kw=dict(lw=0.6, capsize=1.5))
ax.set_xticks(x); ax.set_xticklabels(LAB, fontsize=7); ax.set_ylim(0, 0.75); ax.set_title('(a) First-order indices')
ax.legend(loc='upper left', fontsize=6.3)
ax = axs[1]
ax.bar(x - w/2, b['ST'], w, color=P['blue'], label='$S^T_{F,i}$ FORM (closed form)')
ax.bar(x + w/2, s['ST'], w, color=P['grey'], label='$S^T_{F,i}$ MC (95 % CI)',
       yerr=np.abs(s['ST_ci'] - s['ST']), error_kw=dict(lw=0.6, capsize=1.5))
ax.set_xticks(x); ax.set_xticklabels(LAB, fontsize=7); ax.set_ylim(0, 1.15); ax.set_title('(b) Total-effect indices')
ax.legend(loc='upper left', fontsize=6.3)
ax = axs[2]
pr = b['pairs_top'][:4]; xx = np.arange(len(pr))
ax.bar(xx - 0.2, [b['S2'][p] for p in pr], 0.4, color=P['blue'], label='FORM')
ax.bar(xx + 0.2, [b['S2MC'][p] for p in pr], 0.4, color=P['grey'], label='MC')
ax.set_xticks(xx); ax.set_xticklabels([f'({LABELS[VARS[i]]},{LABELS[VARS[j]]})' for i, j in pr], fontsize=6.5, rotation=20)
ax.set_title('(c) Largest pair indices $S_{F,ij}$'); ax.legend(fontsize=6.3)
fig.suptitle(rf'HEA 200, L = 4 m, k = 1 — $\beta_{{FORM}}$ = {b["beta"]:.3f}, $\beta_{{IS}}$ = {b["IS"]["beta"]:.3f}, '
             f'MC: N = {s["N"]:.0e} per matrix', fontsize=8.5)
fig.tight_layout(); save(fig, 'fig03_sensitivity_base')

# ───────── Fig 4 — boundary conditions ─────────
bc = R['bc']; xb = np.arange(len(bc))
fig, axs = plt.subplots(1, 2, figsize=(W2, W2*0.34))
ax = axs[0]
ax.bar(xb - 0.2, [d['beta'] for d in bc], 0.4, color=P['blue'], label='FORM')
ax.errorbar(xb + 0.2, [d['IS']['beta'] for d in bc],
            yerr=[[d['IS']['beta'] - d['IS']['beta_lo'] for d in bc], [d['IS']['beta_hi'] - d['IS']['beta'] for d in bc]],
            fmt='s', color=P['orange'], ms=4, label='Importance sampling (95 % CI)')
mcb = [(i, d['MC']) for i, d in enumerate(bc) if 'MC' in d]
ax.errorbar([i + 0.2 for i, _ in mcb], [m['beta'] for _, m in mcb],
            yerr=[[m['beta'] - m['beta_lo'] for _, m in mcb], [m['beta_hi'] - m['beta'] for _, m in mcb]],
            fmt='x', color='k', ms=5, label='Crude MC, N = 2e6 (Wilson 95 % CI)')
target(ax)
ax.set_xticks(xb); ax.set_xticklabels([f"{d['label']}\nk={d['k']}, " + r'$\bar\lambda$' + f"={d['lb']:.2f}" for d in bc], fontsize=6.5)
ax.set_ylim(0, 5.4); ax.set_ylabel(r'$\beta$ [–]'); ax.set_title(r'(a) Reliability of EC3-designed columns ($\gamma_{M1}$ = 1.0)')
ax.legend(fontsize=6.0, loc='upper center', ncol=2, framealpha=1)
ax = axs[1]
ax.bar(xb, [d['g_req'] for d in bc], 0.5, color=P['blue'])
for i, d in enumerate(bc):
    ax.text(i, d['g_req'] + 0.005, f"{d['g_req']:.3f}", ha='center', va='bottom', fontsize=7)
ax.axhline(1.0, color='k', lw=0.8, ls=':', label=r'$\gamma_{M1}$ = 1.0 (EN 1993-1-1)')
ax.set_ylim(0.95, 1.25); ax.set_xticks(xb); ax.set_xticklabels([d['label'] for d in bc], fontsize=6.5)
ax.set_ylabel(r'$\gamma_{M1,req}$ [–]'); ax.set_title(r'(b) Partial factor giving $\beta_{FORM}$ = 3.8'); ax.legend(fontsize=6.5)
fig.tight_layout(); save(fig, 'fig04_boundary_conditions')

# ───────── Fig 5 — slenderness: beta and partial factor (both sections) ─────────
fig, axs = plt.subplots(1, 2, figsize=(W2*0.72, W2*0.33))
ax = axs[0]
for sec, col, mk in [('HEA 200', P['blue'], 'o'), ('IPE 300', P['red'], 's')]:
    sw = R['sweep'][sec]; lb = [d['lb'] for d in sw]
    ax.plot(lb, [d['beta'] for d in sw], '-', color=col, marker=mk, ms=2.2, lw=1.0, label=sec)
    ax.plot(lb, [d['IS']['beta'] for d in sw], ' ', marker=mk, mfc='white', mec=col, mew=0.7, ms=3.0)
target(ax); ax.set_ylim(2.9, 4.5); ax.set_xlabel(r'$\bar\lambda$ [–]'); ax.set_ylabel(r'$\beta$ [–]')
ax.set_title('(a) Reliability index of EC3-designed columns', fontsize=7.5); ax.legend(fontsize=6, loc='upper right', framealpha=1)
ax.text(0.03, 0.03, 'lines: FORM; open symbols: IS', transform=ax.transAxes, fontsize=6)
ax = axs[1]
for sec, col, mk in [('HEA 200', P['blue'], 'o'), ('IPE 300', P['red'], 's')]:
    sw = R['sweep'][sec]
    ax.plot([d['lb'] for d in sw], [d['g_req'] for d in sw], '-', color=col, marker=mk, ms=2.2, lw=1.0, label=sec)
ax.axhline(1.0, color='k', ls=':', lw=0.8); ax.set_xlabel(r'$\bar\lambda$ [–]'); ax.set_ylabel(r'$\gamma_{M1,req}$ [–]')
ax.set_title(r'(b) $\gamma_{M1}$ needed for $\beta$ = 3.8', fontsize=7.5); ax.legend(fontsize=6.5)
fig.tight_layout(); save(fig, 'fig05_slenderness')

# ───────── Fig 6 — HEA 200 vs IPE 300 ─────────
ipe = R['ipe']; w = 0.38
fig, axs = plt.subplots(1, 2, figsize=(W2, W2*0.33))
ax = axs[0]
ax.bar(x - w/2, b['alpha']**2, w, color=P['blue'], label=rf'HEA 200 ($\bar\lambda$={b["lb"]:.2f}, curve c)')
ax.bar(x + w/2, ipe['alpha']**2, w, color=P['red'], label=rf'IPE 300 ($\bar\lambda$={ipe["lb"]:.2f}, curve b)')
ax.set_xticks(x); ax.set_xticklabels(LAB, fontsize=7); ax.set_title(r'(a) FORM importance $\alpha_i^2$'); ax.legend(fontsize=6.5)
ax = axs[1]
ax.bar(x - w/2, b['ST'], w, color=P['blue'], label='HEA 200 FORM')
ax.bar(x + w/2, ipe['ST'], w, color=P['red'], label='IPE 300 FORM')
ax.plot(x - w/2, b['SMC']['ST'], 'k_', ms=7, mew=1.2, label='Monte Carlo')
ax.plot(x + w/2, ipe['SMC']['ST'], 'k_', ms=7, mew=1.2)
ax.set_xticks(x); ax.set_xticklabels(LAB, fontsize=7); ax.set_ylim(0, 1.1)
ax.set_title(r'(b) Total-effect indices $S^T_{F,i}$'); ax.legend(fontsize=6.5)
fig.suptitle(rf'S355, L = 4 m, k = 1 — $\beta$ HEA 200 = {b["beta"]:.2f}, IPE 300 = {ipe["beta"]:.2f}', fontsize=8.5)
fig.tight_layout(); save(fig, 'fig06_HEA_vs_IPE')

# ───────── Fig 9 — indices across slenderness (continuous) ─────────
fig, axs = plt.subplots(2, 2, figsize=(W2, W2*0.62))
for col_i, sec in enumerate(['HEA 200', 'IPE 300']):
    sw = R['sweep'][sec]; lb = np.array([d['lb'] for d in sw])
    ax = axs[0, col_i]
    for v in ['Q', 'e0', 'fy', 'thR', 'tf', 'b', 'L', 'E']:
        ax.plot(lb, [d['ST'][VARS.index(v)] for d in sw], '-o', ms=2.5, color=VC[v], label=LABELS[v])
    ax.set_ylim(0, 1.05); ax.set_xlabel(r'$\bar\lambda$ [–]'); ax.set_ylabel('$S^T_{F,i}$')
    ax.set_title(f'({"ab"[col_i]}) {sec} — total-effect indices'); ax.legend(fontsize=6, ncol=4, loc='center right')
    ax = axs[1, col_i]
    for v in ['e0', 'fy', 'thR', 'tf', 'L', 'E']:
        i, j = sorted((VARS.index(v), VARS.index('Q')))
        ax.plot(lb, [d['S2'][i, j] for d in sw], '-o', ms=2.5, color=VC[v], label=f'({LABELS[v]}, $Q$)')
    ax.set_xlabel(r'$\bar\lambda$ [–]'); ax.set_ylabel('$S_{F,ij}$')
    ax.set_title(f'({"cd"[col_i]}) {sec} — second-order indices with $Q$'); ax.legend(fontsize=6, ncol=2)
fig.tight_layout(); save(fig, 'fig09_indices_vs_slenderness')

# ───────── Fig 10 — e0 distribution robustness ─────────
E0 = R['e0dist']; names = {'LN': 'Lognormal (ref.)', 'N': 'Normal (trunc. at 0)', 'GU': 'Gumbel'}
cols = {'LN': P['blue'], 'N': P['red'], 'GU': P['orange']}
fig, axs = plt.subplots(1, 3, figsize=(W2, W2*0.32))
ax = axs[0]; mu, cv = c0.mu_e0, 0.30; xe = np.linspace(1e-6, mu*3, 400)
ml, sl = lnp(mu, cv); bg = cv*mu*np.sqrt(6)/np.pi; ug = mu - 0.5772*bg
ax.plot(xe*1e3, stats.lognorm.pdf(xe, sl, 0, np.exp(ml))/1e3, color=cols['LN'], label=names['LN'])
ax.plot(xe*1e3, stats.norm.pdf(xe, mu, cv*mu)/1e3, color=cols['N'], ls='--', label=names['N'])
ax.plot(xe*1e3, stats.gumbel_r.pdf(xe, ug, bg)/1e3, color=cols['GU'], ls='-.', label=names['GU'])
ax.set_xlabel('$e_0$ [mm]'); ax.set_ylabel('pdf [1/mm]'); ax.set_title(rf'(a) $\mu_{{e0}}$ = {mu*1e3:.2f} mm, CoV 0.30')
ax.legend(fontsize=6.3)
ax = axs[1]; ww = 0.27
for k_, dn in enumerate(['LN', 'N', 'GU']):
    ax.bar(x + (k_ - 1)*ww, E0[dn]['ST'], ww, color=cols[dn], label=names[dn])
ax.set_xticks(x); ax.set_xticklabels(LAB, fontsize=7); ax.set_ylim(0, 1.1); ax.set_title('(b) $S^T_{F,i}$ (FORM)')
ax.legend(fontsize=6.2)
ax = axs[2]; xd = np.arange(3)
ax.bar(xd - 0.2, [E0[d]['beta'] for d in ['LN', 'N', 'GU']], 0.4, color=[cols[d] for d in ['LN', 'N', 'GU']], label='FORM')
ax.errorbar(xd + 0.2, [E0[d]['MC']['beta'] for d in ['LN', 'N', 'GU']],
            yerr=[[E0[d]['MC']['beta'] - E0[d]['MC']['beta_lo'] for d in ['LN', 'N', 'GU']],
                  [E0[d]['MC']['beta_hi'] - E0[d]['MC']['beta'] for d in ['LN', 'N', 'GU']]],
            fmt='x', color='k', label='Crude MC (95 % CI)')
for i, d in enumerate(['LN', 'N', 'GU']):
    ax.text(i - 0.2, E0[d]['beta'] + 0.04, f"{E0[d]['beta']:.3f}", ha='center', fontsize=6.5)
target(ax); ax.set_ylim(0, 4.4); ax.set_xticks(xd); ax.set_xticklabels(['Lognormal', 'Normal', 'Gumbel'])
ax.set_ylabel(r'$\beta$ [–]'); ax.set_title(r'(c) Reliability index'); ax.legend(fontsize=6.2, loc='lower right')
fig.tight_layout(); save(fig, 'fig10_robustness_e0')

# ───────── Fig S1 — beta vs load ratio ─────────
fig, ax = plt.subplots(figsize=(W1, W1*0.7))
for sec, col, mk in [('HEA 200', P['blue'], 'o'), ('IPE 300', P['red'], 's')]:
    a = np.array(R['chiQ'][sec]); ax.plot(a[:, 0], a[:, 1], '-', marker=mk, ms=3, color=col, label=sec)
target(ax); ax.set_xlabel(r'$\chi_Q = Q_k/(G_k+Q_k)$'); ax.set_ylabel(r'$\beta_{FORM}$'); ax.set_ylim(2, 4.2)
ax.set_title('L = 4 m, k = 1, $N_{Ed}=N_{b,Rd}$'); ax.legend(fontsize=6.5)
fig.tight_layout(); save(fig, 'figS1_beta_load_ratio')

# ───────── GMNIA figures 7, 8, S2 ─────────
try:
    Gm = pickle.load(open(RES / 'gmnia_results.pkl', 'rb'))
except FileNotFoundError:
    Gm = None
if Gm:
    fig, axs = plt.subplots(1, 2, figsize=(W2, W2*0.36))
    for k_, (sec, col) in enumerate([('HEA 200', P['blue']), ('IPE 300', P['red'])]):
        sw = Gm['sweep'][sec]; lb = np.array([d['lb'] for d in sw]); ax = axs[k_]
        alp = 0.49 if sec == 'HEA 200' else 0.34
        lc = np.linspace(0.05, 2.3, 300)
        ax.plot(lc, ec3_chi(lc, alp), '-', color='k', lw=1.1, label=f'EC3 curve {"c" if alp > 0.4 else "b"}')
        ax.plot(lc, np.minimum(1/lc**2, 1), ':', color=P['grey'], lw=0.9, label='Euler')
        ax.plot(lb, [d['chi_pr'] for d in sw], 's', mfc='white', mec=col, ms=4.5, label='Perry–Robertson (calibrated $e_0$)')
        ax.plot(lb, [d['chi_eq'] for d in sw], 'o', color=col, ms=3.5, label='GMNIA, equivalent $e_0$ (calibration)')
        ax.plot(lb, [d['chi_ph'] for d in sw], '^', color=P['green'], ms=4.5, label='GMNIA, L/1000 + ECCS res. stress (validation)')
        ax.set_xlim(0, 2.3); ax.set_ylim(0, 1.08); ax.set_xlabel(r'$\bar\lambda$ [–]'); ax.set_ylabel(r'$\chi$ [–]')
        ax.set_title(f'({"ab"[k_]}) {sec}'); ax.legend(fontsize=6, loc='lower left')
    fig.tight_layout(); save(fig, 'fig07_gmnia_chi')
    Nd = Gm['Nd']; fig, ax = plt.subplots(figsize=(W1, W1*0.75))
    ax.plot(Nd['eq'][1][:, 0]*1e3, Nd['eq'][1][:, 1]/1e3, color=P['blue'], label=f'GMNIA, $e_0$ = {Nd["e0"]*1e3:.2f} mm (equivalent)')
    ax.plot(Nd['ph'][1][:, 0]*1e3, Nd['ph'][1][:, 1]/1e3, color=P['green'], ls='--', label='GMNIA, L/1000 + residual stress')
    ax.axhline(Nd['perry']/1e3, color=P['orange'], ls='-.', lw=1, label=f'Perry first yield = {Nd["perry"]/1e3:.0f} kN')
    ax.axhline(Nd['ec3']/1e3, color='k', ls=':', lw=1, label=f'EC3 $\\chi Af_y$ = {Nd["ec3"]/1e3:.0f} kN')
    ax.set_xlabel(r'Mid-height lateral displacement $\delta$ [mm] (incl. $e_0$)'); ax.set_ylabel('N [kN]')
    ax.set_title('HEA 200, L = 4 m'); ax.legend(fontsize=6); ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    fig.tight_layout(); save(fig, 'fig08_gmnia_N_delta')
    cv = Gm['conv']; chosen = {'n_el': 16, 'n_f': 24, 'n_ip': 5}
    fig, axs = plt.subplots(1, 3, figsize=(W2, W2*0.30))
    for k_, (ax, (key, lab)) in enumerate(zip(axs, [('n_el', 'Number of elements'), ('n_f', 'Fibres per flange'),
                                                     ('n_ip', 'Integration points per element')])):
        a = np.array(cv[key]); x, N = a[:, 0], a[:, 1]/1e3
        ax.plot(x, N, '-o', color=P['blue'], ms=3.5, lw=1.1)
        i = list(x).index(chosen[key])
        ax.plot(x[i], N[i], 'o', ms=7, mfc='none', mec=P['red'], mew=1.2, label=f'adopted ({chosen[key]})')
        ax.set_xlabel(lab); ax.set_ylabel(r'$N_{b,\mathrm{GMNIA}}$ [kN]'); ax.set_xticks(x)
        ax.ticklabel_format(axis='y', useOffset=False)
        if key == 'n_ip': ax.set_ylim(N.mean() - 2, N.mean() + 2)
        ax.set_title(f'({"abc"[k_]}) last refinement: {100*(N[-1]/N[-2]-1):+.2f} %', fontsize=7.5)
        ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); save(fig, 'figS2_gmnia_convergence')

# ───────── Fig 1 — EC3 buckling curves and reference cases ─────────
fig, ax = plt.subplots(figsize=(W1*1.25, W1*0.95))
lc = np.linspace(0.01, 3, 400)
for (nm, a), col in zip([('$a_0$', .13), ('$a$', .21), ('$b$', .34), ('$c$', .49), ('$d$', .76)],
                        [P['cyan'], P['green'], P['red'], P['blue'], P['purple']]):
    ax.plot(lc, ec3_chi(lc, a), color=col, lw=1.1, label=f'curve {nm} ($\\alpha$ = {a})')
ax.plot(lc, np.minimum(1/lc**2, 1), 'k:', lw=0.9, label='Euler')
for sec, mk, a in [('HEA 200', 'o', .49), ('IPE 300', 's', .34)]:
    c = Column(sec, 4.0); ax.plot(c.lb, c.chi, mk, color='k', mfc='white', ms=5, zorder=5)
    ax.annotate(f'{sec}, L = 4 m\n$\\bar\\lambda$ = {c.lb:.3f}, $\\chi$ = {c.chi:.4f}', (c.lb, c.chi),
                xytext=(c.lb + 0.35, c.chi + 0.12), fontsize=6.5, arrowprops=dict(arrowstyle='->', lw=0.7))
ax.set_xlim(0, 3); ax.set_ylim(0, 1.08); ax.set_xlabel(r'$\bar\lambda$ [–]'); ax.set_ylabel(r'$\chi$ [–]')
ax.legend(fontsize=6.3, loc='upper right'); fig.tight_layout(); save(fig, 'fig01_buckling_curves')
