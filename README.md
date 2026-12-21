# Learner readiness as an indirect measurand: calibration, uncertainty budget and definitional uncertainty

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25470984.svg)](https://doi.org/10.5281/zenodo.25470984)


Code for the manuscript "Learner readiness for an unpractised skill as an indirect measurand: calibration,
uncertainty budget and definitional uncertainty" (H.B. Truong, submitted to *Measurement*).

Environment (as reported in the analysis container): Python 3.13.18; numpy 2.5.3, pandas 3.0.5, scipy 1.18.1,
scikit-learn 1.10.0, torch 2.16.0 (CPU), matplotlib 3.11.2. Four CPU cores; a full run takes about one hour.

## Data (not redistributed)
- ASSISTments 2009-2010 skill-builder, corrected release: `skill_builder_data_corrected.csv`
  (figshare, https://doi.org/10.6084/m9.figshare.25309000).
- ASSISTments 2017 competition data and KDD Cup 2010 Algebra I 2005-2006 (PSLC DataShop), converted to CSV with
  columns `user_id, order, skills, correct, original` (multiple skills joined with `~~`).
Set the data paths at the top of `run_all.py`, `seq2.py`, `split2.py`, `logit_unc.py`, `rep2.py`, `sens2.py`,
`condcal.py` and `worked.py`. Outputs are written to `/tmp/out2/` (edit `O` in the scripts to change).

## Order of execution
| Step | Command | What it produces |
|---|---|---|
| 1 | `python run_all.py a09 20`; `python run_all.py a17 10`; `python run_all.py alg 10` | events, graph, weight ablation, calibration, strata, LPU vs Monte Carlo (10^4, 10^5), parameter bootstrap with/without structural change, joint MCM of the measured value, posterior-predictive check, repeatability |
| 2 | `python seq2.py a09 pykt`; `python seq2.py a17`; `python seq2.py alg` | DKT ensemble, SAKT, pyKT-configured DKT |
| 3 | `python split2.py {a09,a17,alg}` | two DKT references trained on disjoint halves of the training learners |
| 4 | `python logit_unc.py {a09,a17,alg}` | uncertainty of the raw Rasch-type logistic function |
| 5 | `python post_seq.py {a09,a17,alg}` | DKT calibration and budget, comparison of functions |
| 6 | `python post3.py {a09,a17,alg}` | definitional component by stacked covariance (Eq. 10), within-bin calibration check |
| 6b | `python post5.py {a09,a17,alg}` | uncertainty about the measurand, u_R = (u_D² + u_c²)^1/2, and its lower bound without u_μ (Eq. 8) |
| 7 | `python rep2.py a09 20`; `python rep2.py a17 10`; `python rep2.py alg 10` | repeated-partition AUCs, training-data calibration decision |
| 8 | `python sens2.py a09`; `python ud_robust.py`; `python condcal.py {a09,a17,alg}`; `python worked.py` | sensitivity, robustness of u_D to the reference, conditional calibration, worked budget |
| 9 | `python figs5.py`; `python eqs5.py`; `python build5.py` | figures and manuscript build (needs pandoc, python-docx) |

## Seeds
Partition 42; repetitions 100-119; cluster bootstrap 1 (Table 2), 9 (ECE CI), 31 (Table 8); calibration cross-fitting 7;
second-level cross-fit 8; DKT ensemble seeds 0-4; split-half references seeds 100-101, learner split seed 123.

## Licence
Code: MIT. Data remain under the licences of their providers.
