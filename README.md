# Reliability-Based Assessment of Steel Columns Under Buckling: Closed-Form FORM Sensitivity Indices and GMNIA Validation

Code accompanying the paper

> M. Hamhami, N. Elmeiche, I. Mechab, S. M. Daoud, Z. R. Harrat.
> **Reliability-Based Assessment of Steel Columns Under Buckling: Closed-Form FORM Sensitivity Indices and GMNIA Validation.**
> *Mechanics Based Design of Structures and Machines* (2026). DOI: (https://doi.org/10.1080/15397734.2026.2780764)

The scripts reproduce every table and figure of the paper: the stochastic model (Table 1), the
reliability and sensitivity results (Tables 2–5, Figures 2–6, 10, 11, S1) and the GMNIA analyses
in OpenSees (Table 6, Figures 7–9, S2).

## Contents

```
steel-column-buckling-reliability/
├── src/
│   └── column_reliability.py   # probabilistic model, limit state, FORM, Sobol' indices, MC, IS
├── scripts/
│   ├── run_reliability.py      # Tables 1–5, data of Figs 2–6, 10, 11, S1  -> results/results.pkl
│   ├── run_gmnia.py            # GMNIA (OpenSeesPy), Table 6, Figs 7–9, S2 -> results/gmnia_results.pkl
│   └── make_figures.py         # Figures 1–11, S1, S2 (PNG 300 dpi + SVG)   -> figures/
├── results/
│   └── reference/              # outputs of the runs used in the paper (text logs)
├── figures/                    # figures as published
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Method in brief

* **Limit state** (Eq. 2.6): `g = θR · Nb(fy, E, b, h, tf, tw, L, e0) − θE (G + Q)`, with `Nb` the
  Perry–Robertson first-yield resistance (Eq. 2.4). One continuous expression is used for every
  slenderness; it tends to the squash load for stocky columns and to the Euler load for slender ones.
* **Imperfection**: lognormal bow `e0` whose mean is calibrated to the EN 1993-1-1 buckling curve,
  `μe0 = α(λ̄ − 0.2) Wel,z / A` (curve c for HEA 200, curve b for IPE 300).
* **Cross-section**: random `b, h, tf, tw` (nominal root radius); `A`, `Iz`, `Wel,z` are derived,
  so their correlation follows from the dimensions.
* **Stochastic model**: 12 independent variables after JCSS (2001) and Holický (2009); imposed load
  as the 50-year maximum (Gumbel). Columns are designed to EN 1993-1-1 at full utilisation
  (`1.35 Gk + 1.5 Qk = Nb,Rd`, `γM1 = 1.0`); target `β = 3.8` (EN 1990, RC2).
* **Reliability**: FORM (SLSQP, six starting points; Hasofer–Lind index), importance sampling at the
  design point, crude Monte Carlo with Wilson intervals. Because the imposed load is Gumbel-distributed,
  failure probabilities are reported from importance sampling / Monte Carlo for every design case and
  compared with the target `pF,t = Φ(−3.8) = 7.2e-5`.
* **Sensitivity**: closed-form first-order, total-effect and second-order Sobol' indices of the
  failure indicator from the FORM design point (Papaioannou & Straub, 2025), exact for the linearised
  limit state; verified with Monte Carlo pick-freeze estimators (Saltelli et al., 2010 for first
  order; Jansen, 1999 for total effect) and bootstrap confidence intervals.
* **GMNIA**: 2-D OpenSeesPy model, `forceBeamColumn` (Gauss–Lobatto, 5 points), corotational
  transformation, fibre section with root fillets, Steel01 (bilinear, linear kinematic hardening,
  b = 0.001, no isotropic hardening); equivalent bow (calibration check), L/1000 bow without and with
  ECCS residual stresses (effect of residual stresses; independent validation), residual-stress
  amplitude study, failure mode (deformed shape and fibre stresses at and after the peak load);
  mesh, fibre and integration-point convergence study.

## Installation

Python ≥ 3.10.

```bash
git clone https://github.com/<user>/steel-column-buckling-reliability.git
cd steel-column-buckling-reliability
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`openseespy` is only needed for `run_gmnia.py`. On Windows, if OpenSeesPy fails to load
(`tcl86t.dll` not found), install it in a fresh environment with a Python version supported by
the current OpenSeesPy release.

## Usage

Run from the repository root:

```bash
python scripts/run_reliability.py   # ~15 min (Monte Carlo up to 4×10^6 samples)
python scripts/run_gmnia.py         # about 1 min
python scripts/make_figures.py      # needs the two .pkl files in results/
```

The text output of each run is printed to the console; `run_reliability.py` also writes
`results/tables_reliability.txt`. The logs of the runs reported in the paper are in
`results/reference/` for comparison. Monte Carlo results use fixed random seeds, so a re-run
reproduces them up to platform-dependent floating-point differences.

Using the model directly:

```python
import sys; sys.path.insert(0, "src")
from column_reliability import Column, form

col = Column("HEA 200", 4.0)          # L = 4 m, k = 1.0, designed to EC3
res = form(col)
print(col.lb, col.mu_e0, res["beta"])  # 1.051, 0.01035 m, 3.159
```

## Main results (HEA 200, S355, L = 4 m, pinned–pinned)

| Quantity | Value |
|---|---|
| β FORM / IS / crude MC (N = 4×10⁶) | 3.159 / 3.105 / 3.100 |
| Σ first-order indices, closed form / MC | 0.124 / 0.144 |
| Total effect: Q, e0, θR = θE, fy | 0.98, 0.71, 0.39, 0.34 |
| Largest pair index (e0, Q), closed form / MC | 0.173 / 0.155 |
| β of EC3-designed columns, λ̄ = 0.26–2.34 (IS) | 3.09–3.43 |
| pF of EC3-designed columns (IS) / target | 3.1e-4 – 1.0e-3 / 7.2e-5 |
| pF,IS / pF,FORM (all designed columns) | 1.07–1.22 |
| GMNIA (L/1000 + ECCS RS) above EC3 curve | +0.4 to +7.8 % (HEA 200), +0.6 to +4.6 % (IPE 300) |
| Effect of ECCS residual stresses on GMNIA resistance | −6.5 to −22.1 % (HEA 200), −3.1 to −12.6 % (IPE 300) |

## Citation

If you use this code, please cite the paper above and this repository (see `CITATION.cff`;
the archived version has a Zenodo DOI).

## Licence

MIT — see `LICENSE`.

## Contact

Mouloud Hamhami — Civil and Environmental Engineering Laboratory (LGCE), Djilali Liabes University,
Sidi Bel Abbes, Algeria — hamhamimouloud@gmail.com
