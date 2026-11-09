"""
run_gmnia.py - GMNIA (OpenSeesPy) of Section 7.1, Table 6, Figures 7, 8 and S2
==========================================================================
  Model  : 2-D, weak-axis (z-z) flexural buckling, pinned-pinned column.
  Section: fibre section incl. flanges, web and the four root fillets
           (A and I_z reproduce the catalogue values).
  Element: forceBeamColumn, Gauss-Lobatto integration, corotational transformation.
  Steel  : Steel01, f_y = 355 MPa, E = 210 GPa, hardening ratio b = 0.001.
  Solver : DisplacementControl on the mid-height lateral DOF, KrylovNewton,
           NormDispIncr 1e-8, adaptive step halving; peak load = N_b,GMNIA.
Two imperfection sets:
  (EQ) equivalent bow e0 = alpha (lambda - 0.2) W_el,z / A (EC3 calibration,
       no residual stresses)  -> isolates first-yield (Perry) vs peak (GMNIA);
  (PH) physical imperfections NOT used in the calibration: bow L/1000 +
       ECCS residual stresses (linear, +/-0.5 f_y in flanges if h/b <= 1.2,
       +/-0.3 f_y if h/b > 1.2; self-equilibrated) -> independent validation
       against the EC3 buckling curve.
Plus mesh / fibre / integration-point convergence study.
"""
import numpy as np, pickle, time, sys
import openseespy.opensees as ops
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
from column_reliability import SECTIONS, section_props, ec3_chi

FY, E = 355e6, 210e9


def fibres(S, n_f, n_w=4):
    """Return list of (z, area, sigma_res_factor) for the weak-axis fibre section."""
    b, h, tf, tw, r = S['b'], S['h'], S['tf'], S['tw'], S['r']
    out = []
    for j in range(n_f):                                  # each flange: n_f strips along the width
        z = -b/2 + (j + 0.5)*b/n_f
        rs = 1 - 4*abs(z)/b
        for _ in range(2):
            out.append((z, b*tf/n_f, rs))
    hw = h - 2*tf
    for j in range(n_w):
        z = -tw/2 + (j + 0.5)*tw/n_w
        out.append((z, hw*tw/n_w, 0.0))
    Af = (1 - np.pi/4)*r**2; zf = tw/2 + (1 - 2/(3*(4 - np.pi)))*r
    for s in (-1, 1):
        for _ in range(2):
            out.append((s*zf, Af, 0.0))
    return out


def gmnia(sec, L, e0, res=0.0, n_el=16, n_f=24, n_ip=5, return_curve=False):
    S = SECTIONS[sec]
    ops.wipe(); ops.model('basic', '-ndm', 2, '-ndf', 3)
    nn = n_el + 1
    for i in range(nn):
        y = i*L/n_el; ops.node(i + 1, e0*np.sin(np.pi*y/L), y)
    ops.fix(1, 1, 1, 0); ops.fix(nn, 1, 0, 0)
    ops.uniaxialMaterial('Steel01', 1, FY, E, 0.001)
    ops.section('Fiber', 1, '-GJ', 1.0e6)
    tag = 10
    for z, a, rs in fibres(S, n_f):
        if res and rs:
            ops.uniaxialMaterial('InitStressMaterial', tag, 1, res*FY*rs); ops.fiber(z, 0.0, a, tag); tag += 1
        else:
            ops.fiber(z, 0.0, a, 1)
    ops.beamIntegration('Lobatto', 1, 1, n_ip)
    ops.geomTransf('Corotational', 1)
    for i in range(n_el):
        ops.element('forceBeamColumn', i + 1, i + 1, i + 2, 1, 1)
    A, Iz, _ = section_props(S['b'], S['h'], S['tf'], S['tw'], S['r'])
    Nref = A*FY
    ops.timeSeries('Linear', 1); ops.pattern('Plain', 1, 1); ops.load(nn, 0.0, -Nref, 0.0)
    mid = n_el//2 + 1
    ops.system('BandGeneral'); ops.numberer('RCM'); ops.constraints('Plain')
    ops.test('NormDispIncr', 1e-8, 100, 0); ops.algorithm('KrylovNewton')
    du = max(e0, L/1000)/50
    ops.integrator('DisplacementControl', mid, 1, du); ops.analysis('Static')
    Np, hist = 0.0, []
    for _ in range(4000):
        ok = ops.analyze(1)
        while ok != 0 and du > 1e-7:
            du /= 2; ops.integrator('DisplacementControl', mid, 1, du); ok = ops.analyze(1)
        if ok != 0:
            break
        N = ops.getTime()*Nref; u = ops.nodeDisp(mid, 1)
        hist.append((u, N)); Np = max(Np, N)
        if N < 0.85*Np and len(hist) > 20:
            break
        if u > 0.05*L:
            break
    ops.wipe()
    return (Np, np.array(hist)) if return_curve else Np


def perry(sec, L, e0):
    S = SECTIONS[sec]; A, Iz, W = section_props(S['b'], S['h'], S['tf'], S['tw'], S['r'])
    Nc = np.pi**2*E*Iz/L**2; eta = e0*A/W; s = FY*A + (1 + eta)*Nc
    return (s - np.sqrt(s**2 - 4*FY*A*Nc))/2


def lam(sec, L):
    S = SECTIONS[sec]; A, Iz, W = section_props(S['b'], S['h'], S['tf'], S['tw'], S['r'])
    return np.sqrt(A*FY/(np.pi**2*E*Iz/L**2)), A, W


if __name__ == '__main__':
    T0 = time.time(); R = {}
    # ── convergence (HEA 200, L = 4 m, EQ imperfection) ──
    lb, A, W = lam('HEA 200', 4.0); e0 = SECTIONS['HEA 200']['alpha']*(lb - 0.2)*W/A
    conv = {}
    print('CONVERGENCE — HEA 200, L = 4 m, e0 = %.2f mm' % (e0*1e3))
    for key, vals in [('n_el', [2, 4, 8, 16, 32]), ('n_f', [4, 8, 16, 24, 48]), ('n_ip', [3, 4, 5, 7])]:
        conv[key] = []
        for v in vals:
            kw = dict(n_el=16, n_f=24, n_ip=5); kw[key] = v
            Nb = gmnia('HEA 200', 4.0, e0, **kw); conv[key].append((v, Nb))
            print(f'  {key}={v:3d}: N_b = {Nb/1e3:8.2f} kN')
    lb, A, W = lam('HEA 200', 4.0)
    lbs, As, Ws = lam('HEA 200', 0.5)
    conv['res_check_squash'] = (gmnia('HEA 200', 0.5, 0.5e-3)/(As*FY), gmnia('HEA 200', 0.5, 0.5e-3, res=0.5)/(As*FY))
    print('  squash check (L=0.5 m, lam=%.3f): N/(A fy) = %.4f (no RS), %.4f (RS)' % (lbs, *conv['res_check_squash']))
    R['conv'] = conv

    # ── parametric sweep ──
    R['sweep'] = {}
    for sec, Ls in [('HEA 200', [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0]),
                    ('IPE 300', [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0])]:
        S = SECTIONS[sec]; res = 0.5 if S['h']/S['b'] <= 1.2 else 0.3
        rows = []
        print(f'\n{sec} (curve {S["curve"]}, residual stress {res} fy)')
        print(f'  {"L":>4} {"lam":>6} {"chi_EC3":>8} {"chi_PR":>7} {"chi_EQ":>7} {"chi_PH":>7} {"EQ/PR":>6} {"PH/EC3":>7}')
        for L in Ls:
            lb, A, W = lam(sec, L); e0 = S['alpha']*max(lb - 0.2, 0)*W/A
            chi = float(ec3_chi(lb, S['alpha']))
            Npr = perry(sec, L, max(e0, 1e-9))
            Neq = gmnia(sec, L, max(e0, 1e-6))
            Nph, curve = gmnia(sec, L, L/1000, res=res, return_curve=True)
            d = dict(L=L, lb=lb, chi=chi, chi_pr=Npr/(A*FY), chi_eq=Neq/(A*FY), chi_ph=Nph/(A*FY), e0=e0, curve=curve)
            rows.append(d)
            print(f'  {L:4.1f} {lb:6.3f} {chi:8.4f} {d["chi_pr"]:7.4f} {d["chi_eq"]:7.4f} {d["chi_ph"]:7.4f} '
                  f'{d["chi_eq"]/d["chi_pr"]:6.3f} {d["chi_ph"]/chi:7.3f}')
        R['sweep'][sec] = rows
        ph = np.array([r['chi_ph']/r['chi'] for r in rows]) - 1
        eq = np.array([r['chi_eq']/r['chi_pr'] for r in rows]) - 1
        print(f'  PH vs EC3: mean {100*ph.mean():+.1f} %, range [{100*ph.min():+.1f}, {100*ph.max():+.1f}] %')
        print(f'  EQ vs Perry (peak vs first yield): mean {100*eq.mean():+.1f} %, max {100*eq.max():+.1f} %')
    # N-delta at L = 4 m, HEA
    lb, A, W = lam('HEA 200', 4.0); e0 = SECTIONS['HEA 200']['alpha']*(lb - 0.2)*W/A
    R['Nd'] = dict(eq=gmnia('HEA 200', 4.0, e0, return_curve=True),
                   ph=gmnia('HEA 200', 4.0, 4.0/1000, res=0.5, return_curve=True),
                   perry=perry('HEA 200', 4.0, e0), ec3=float(ec3_chi(lb, 0.49))*A*FY, e0=e0)
    pickle.dump(R, open(RES / 'gmnia_results.pkl', 'wb'))
    print(f'\nDone in {time.time()-T0:.0f} s')
