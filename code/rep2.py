"""Revision 3 (N5, N6): discrimination of all readings over repeated partitions, and the keep-or-calibrate
decision made on cross-fitted TRAINING data. usage: python rep2.py {a09|a17|alg} NPART"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C; import mlib as L
from sklearn.metrics import roc_auc_score as AUC, brier_score_loss as BS
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
name = sys.argv[1]; NP = int(sys.argv[2])
if name == 'a09': d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
elif name == 'a17': d, names = L.load_generic(C.DATA + '/full/assist2017_full.csv')
else: d, names = L.load_generic(C.DATA + '/full/algebra2005_full.csv')
K = max(names) + 1; ev, _ = L.build_events(d); users = sorted(set(d.user_id))
def feats(evs, dt):
    a = np.array([(e[5] + .5) / (e[6] + 1) for e in evs]); nall = np.array([e[6] for e in evs], float)
    return np.column_stack([logit(np.array([dt.get(e[1], dt['_all']) for e in evs])), logit(a), np.log1p(nall)])
def diffs(evs):
    s = {}
    for e in evs: v = s.setdefault(e[1], [0, 0]); v[0] += e[2]; v[1] += 1
    out = {t: (k + .5) / (n + 1) for t, (k, n) in s.items()}; out['_all'] = np.mean([e[2] for e in evs]); return out
def fit_lr(evs):
    dt = diffs(evs); return LogisticRegression(C=1e6, max_iter=2000).fit(feats(evs, dt), [e[2] for e in evs]), dt
def run(seed):
    tr, te = L.split_users(users, seed); evtr = [e for e in ev if e[0] in tr]; evte = [e for e in ev if e[0] in te]
    base = float(np.mean([e[2] for e in evtr])); W, _ = L.fit_graph(evtr); Wu, _ = L.fit_graph(evtr, mode='uniform')
    F = L.Flat(evte, K); w = F.wvec(W); y = F.y
    phi, has = F.wmean(w, base=base)
    sc = dict(phi=phi, uniform=F.wmean(F.wvec(Wu), base=base)[0], mastery=F.mastery_only(base), fmax=F.fmax(w, base=base),
              crisp=F.crisp(w, float(np.median(list(W.values())))))
    lr, dt = fit_lr(evtr); sc['logistic'] = lr.predict_proba(feats(evte, dt))[:, 1]
    out = {k: AUC(y, v) for k, v in sc.items()}; out['seed'] = seed; out['brier_logistic'] = BS(y, sc['logistic'])
    return out, (tr, evtr, base)
def decision(tr, evtr, base):
    """out-of-fold predictions on training learners, then a second-level learner-fold cross-fit of g on them"""
    trl = np.array(sorted(tr)); np.random.default_rng(7).shuffle(trl); folds = np.array_split(trl, 5)
    P = {'graph': [], 'logistic': []}; Y = []; U = []
    for f in folds:
        fs = set(f.tolist()); ein = [e for e in evtr if e[0] not in fs]; eout = [e for e in evtr if e[0] in fs]
        Wf, _ = L.fit_graph(ein); Ff = L.Flat(eout, K); P['graph'].append(Ff.wmean(Ff.wvec(Wf), base=base)[0])
        lr, dt = fit_lr(ein); P['logistic'].append(lr.predict_proba(feats(eout, dt))[:, 1]); Y.append(Ff.y); U.append(Ff.uid)
    Y = np.concatenate(Y); U = np.concatenate(U); res = {}
    uu = np.unique(U); rng = np.random.default_rng(8); rng.shuffle(uu); f2 = np.array_split(uu, 5)
    for k in P:
        p = np.clip(np.concatenate(P[k]), 0, 1); pc = np.zeros_like(p)
        for f in f2:
            m = np.isin(U, f); pc[m] = L.iso_fit(p[~m], Y[~m]).predict(p[m])
        res[k] = dict(ece_raw=L.ece(p, Y)[0], ece_cal=L.ece(pc, Y)[0], floor=L.ece_null(p), brier_raw=BS(Y, p), brier_cal=BS(Y, pc), n=len(Y))
    return res
R = {}
m0, aux = run(42); R['main'] = m0; R['decision'] = decision(*aux); print('main', m0, R['decision'], flush=True)
R['rep'] = []
for s in range(100, 100 + NP):
    r, _ = run(s); R['rep'].append(r); print(r, flush=True)
pickle.dump(R, open(f'{C.OUT}/{name}_rep2.pkl', 'wb'))
