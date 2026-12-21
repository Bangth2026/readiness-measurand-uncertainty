"""Revision 3 (N1, N3, N6): covariance estimator of the definitional (information) component from two DKT references
trained on disjoint halves of the training learners, conditional-calibration check of the reference within bins of the
measured value, stacking of the measured value into the reference, and the uncertainty about the measurand given the
reading, u_R = (u_D^2 + u_W^2 + u_g^2)^1/2, kept separate from the repeatability characteristic u_c.
usage: python post3.py {a09|a17|alg}"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C; import mlib as L
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
name = sys.argv[1]
E = np.load(f'{C.OUT}/{name}_events.npz', allow_pickle=True); S = pickle.load(open(f'{C.OUT}/{name}_seq.pkl', 'rb'))
H = pickle.load(open(f'{C.OUT}/{name}_split.pkl', 'rb')); LG = pickle.load(open(f'{C.OUT}/{name}_logit_unc.pkl', 'rb'))
ok = S['ok'] & E['has']; y = E['y'][ok]; uid = E['uid'][ok]
uu = np.unique(uid); rng = np.random.default_rng(7); rng.shuffle(uu); folds = np.array_split(uu, 5)
cl = lambda p: logit(np.clip(p, 1e-4, 1 - 1e-4))
def cf_iso(p):
    out = np.zeros_like(p)
    for f in folds:
        m = np.isin(uid, f); out[m] = L.iso_fit(p[~m], y[~m]).predict(p[m])
    return out
def cf_stack(p, v):
    X = np.column_stack([cl(p), cl(v), cl(p) * cl(v)]); out = np.zeros_like(p)
    for f in folds:
        m = np.isin(uid, f); out[m] = LogisticRegression(C=1.0, max_iter=1000).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return out
full = cf_iso(S['dkt_ens'][:, ok].mean(0)); A = cf_iso(H['dkt_A'][ok]); B = cf_iso(H['dkt_B'][ok])
funcs = {'graph': (E['phic'][ok], E['u_w'][ok], E['u_g'][ok], E['u_c'][ok]),
         'logistic': (LG['p'][ok], LG['u_w'][ok], np.zeros(ok.sum()), LG['u_c'][ok])}
R = dict(n=int(ok.sum()), auc_A=None)
from sklearn.metrics import roc_auc_score as AUC
R['auc'] = dict(full=AUC(y, full), A=AUC(y, A), B=AUC(y, B))
for fn, (val, uw, ug, uc) in funcs.items():
    e_ = np.unique(np.quantile(val, np.linspace(0, 1, 11))); e_[-1] += 1e-9
    sA = cf_stack(H['dkt_A'][ok], val); sB = cf_stack(H['dkt_B'][ok], val)
    uD_var = np.zeros_like(val); uD_cov = np.zeros_like(val); uD_stk = np.zeros_like(val); rows = []
    for lo, hi in zip(e_[:-1], e_[1:]):
        m = (val >= lo) & (val < hi)
        if m.sum() < 30: continue
        v_full = full[m].var(ddof=1); c_ab = np.cov(A[m], B[m])[0, 1]; c_st = np.cov(sA[m], sB[m])[0, 1]
        uD_var[m] = np.sqrt(v_full); uD_cov[m] = np.sqrt(max(c_ab, 0)); uD_stk[m] = np.sqrt(max(c_st, 0))
        X = np.column_stack([np.ones(m.sum()), full[m]]); b = np.linalg.lstsq(X, y[m], rcond=None)[0]
        Xs = np.column_stack([np.ones(m.sum()), 0.5 * (sA[m] + sB[m])]); bs = np.linalg.lstsq(Xs, y[m], rcond=None)[0]
        rows.append(dict(stack_slope=float(bs[1]), mean_val=float(val[m].mean()), n=int(m.sum()), sd_full=float(np.sqrt(v_full)), sd_A=float(A[m].std(ddof=1)),
                         sd_B=float(B[m].std(ddof=1)), cov_AB=float(c_ab), corr_AB=float(np.corrcoef(A[m], B[m])[0, 1]),
                         cov_stack=float(c_st), cal_intercept=float(b[0]), cal_slope=float(b[1])))
    uR = np.sqrt(uD_stk ** 2 + uw ** 2 + ug ** 2)
    R[fn] = dict(rows=rows, u_c=float(np.median(uc)), u_W=float(np.median(uw)), u_g=float(np.median(ug)),
                 uD_var=float(np.median(uD_var)), uD_cov=float(np.median(uD_cov)), uD_stack=float(np.median(uD_stk)),
                 u_R=float(np.median(uR)), U_R=float(np.median(2 * uR)), share_D=float(np.mean(uD_stk ** 2 / np.maximum(uR ** 2, 1e-12))),
                 frac_UR010=float(np.mean(2 * uR < 0.10)), frac_UR020=float(np.mean(2 * uR < 0.20)),
                 ratio_D_c=float(np.median(uD_stk) / np.median(uc)), slope_med=float(np.median([r['cal_slope'] for r in rows])), stack_slope_med=float(np.median([r['stack_slope'] for r in rows])))
    R[fn]['per_event'] = dict(uD=uD_stk, uR=uR, uD_var=uD_var, uD_cov=uD_cov)
    print(fn, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[fn].items() if k not in ('rows', 'per_event')}, flush=True)
    for r in rows: print('   ', {k: round(v, 3) for k, v in r.items()})
print('auc', R['auc'])
pickle.dump(R, open(f'{C.OUT}/{name}_post3.pkl', 'wb'))
