"""Model (definitional) uncertainty u_D and application of the procedure to DKT.
usage: python post_seq.py {a09|a17|alg}"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
import mlib as L
from sklearn.metrics import roc_auc_score as AUC, brier_score_loss as BS
name = sys.argv[1]
E = np.load(f'{C.OUT}/{name}_events.npz', allow_pickle=True); S = pickle.load(open(f'{C.OUT}/{name}_seq.pkl', 'rb'))
ok = S['ok'] & E['has']
y = E['y'][ok]; uid = E['uid'][ok]
pD = S['dkt_ens'][:, ok].mean(0); uD_ens = S['dkt_ens'][:, ok].std(0, ddof=1)
# cross-fitted calibration of DKT over test students (DKT outputs on its own training students are in-sample)
uu = np.unique(uid); rng = np.random.default_rng(7); rng.shuffle(uu); folds = np.array_split(uu, 5)
pDc = np.zeros_like(pD); pairs_x, pairs_y, pairs_u = pD, y, uid
for f in folds:
    m = np.isin(uid, f); g = L.iso_fit(pD[~m], y[~m]); pDc[m] = g.predict(pD[m])
# bootstrap of the DKT calibration (students) for u_g
ul, inv = np.unique(uid, return_inverse=True); idx = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
G = []
for m in range(200):
    ii = np.concatenate([idx[j] for j in rng.integers(0, len(ul), len(ul))]); G.append(L.iso_fit(pD[ii], y[ii]).predict(pD))
u_gD = np.std(G, 0, ddof=1)
ens_c = np.stack([L.iso_fit(pD, y).predict(S['dkt_ens'][s, ok]) for s in range(5)]); u_ensc = ens_c.std(0, ddof=1)
u_cD = np.sqrt(u_ensc ** 2 + u_gD ** 2)
R = dict(n=int(ok.sum()))
R['dkt'] = dict(auc=AUC(y, pD), auc_cal=AUC(y, pDc), ece_raw=L.ece(pD, y)[0], ece_cal=L.ece(pDc, y)[0], brier_raw=BS(y, pD), brier_cal=BS(y, pDc),
                u_ens_raw=float(np.median(uD_ens)), u_ens_cal=float(np.median(u_ensc)), u_g=float(np.median(u_gD)),
                u_c=float(np.median(np.sqrt(u_ensc ** 2 + u_gD ** 2))), train_s=S['dkt_train_s'])
# lower bound of the model component: dispersion of calibrated DKT readiness among events with the same measured value
def uD_for(val, nb=10):
    e_ = np.quantile(val, np.linspace(0, 1, nb + 1)); e_[-1] += 1e-9; out = np.zeros_like(val); rows = []
    for lo, hi in zip(e_[:-1], e_[1:]):
        m = (val >= lo) & (val < hi)
        if m.sum() > 1:
            sd = pDc[m].std(ddof=1); own = np.mean(u_cD[m] ** 2)  # remove the DKT reference's own uncertainty
            out[m] = np.sqrt(max(sd ** 2 - own, 0.0)); rows.append((float(val[m].mean()), float(sd), float(out[m][0]), int(m.sum())))
    return out, rows
for nm, val, uc in [('phi', E['phic'][ok], E['u_c'][ok]), ('pfa', E['p_lrc'][ok], E['u_lr'][ok])]:
    uDm, rows = uD_for(val); ut = np.sqrt(uc ** 2 + uDm ** 2)
    R['uD_' + nm] = dict(u_c=float(np.median(uc)), u_D=float(np.median(uDm)), u_tot=float(np.median(ut)), frac_Utot010=float(np.mean(2 * ut < 0.10)),
                         frac_Uc010=float(np.mean(2 * uc < 0.10)), frac_Utot020=float(np.mean(2 * ut < 0.20)), U_tot_med=float(np.median(2*ut)), share_D=float(np.mean(uDm ** 2 / ut ** 2)), rows=rows)
scores = dict(phi=E['phi'][ok], phic=E['phic'][ok], pfa=E['p_lr'][ok], dkt=pD, sakt=S['sakt'][ok])
if 'dkt_pykt' in S: scores['dkt_pykt'] = S['dkt_pykt'][ok]
b, dl, _ = L.cluster_boot(uid, y, scores, B=1000, seed=31, pairs=[('dkt', 'phi'), ('sakt', 'phi'), ('pfa', 'phi'), ('dkt', 'pfa')] + ([('dkt_pykt', 'dkt')] if 'dkt_pykt' in S else []))
R['cmp'] = b; R['cmp_delta'] = dl; R['brier'] = {k: BS(y, np.clip(v, 0, 1)) for k, v in scores.items()}
R['seq_meta'] = {k: S[k] for k in S if k.endswith('_s') or k.startswith('pykt')}
print(R)
pickle.dump(R, open(f'{C.OUT}/{name}_post.pkl', 'wb'))
