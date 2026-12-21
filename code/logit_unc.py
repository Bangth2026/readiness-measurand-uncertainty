"""Revision 3: per-event uncertainty of the RAW logistic (Rasch-type) indication, which the keep-or-calibrate rule retains.
u_mu: LPU through the learner-ability input; u_W: learner-level bootstrap of difficulties and coefficients (M = 200);
u_c = (u_mu^2 + u_W^2)^1/2. Same events and order as {name}_events.npz. usage: python logit_unc.py {a09|a17|alg}"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C; import mlib as L
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
name = sys.argv[1]
if name == 'a09': d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
elif name == 'a17': d, names = L.load_generic(C.DATA + '/full/assist2017_full.csv')
else: d, names = L.load_generic(C.DATA + '/full/algebra2005_full.csv')
ev, _ = L.build_events(d); G = pickle.load(open(f'{C.OUT}/{name}_graph.pkl', 'rb')); tr, te = G['tr'], G['te']
evtr = [e for e in ev if e[0] in tr]; evte = [e for e in ev if e[0] in te]
E = np.load(f'{C.OUT}/{name}_events.npz', allow_pickle=True); assert len(evte) == len(E['y'])
def feats(evs, dt):
    a = np.array([(e[5] + .5) / (e[6] + 1) for e in evs]); nall = np.array([e[6] for e in evs], float)
    return np.column_stack([logit(np.array([dt.get(e[1], dt['_all']) for e in evs])), logit(a), np.log1p(nall)]), a, nall
def diffs(evs, w=None):
    s = {}
    for i, e in enumerate(evs):
        m = 1 if w is None else w[i]; v = s.setdefault(e[1], [0., 0.]); v[0] += m * e[2]; v[1] += m
    out = {t: (k + .5) / (n + 1) for t, (k, n) in s.items()}; out['_all'] = np.mean([e[2] for e in evs]); return out
dt = diffs(evtr); X, _, _ = feats(evtr, dt); lr = LogisticRegression(C=1e6, max_iter=2000).fit(X, [e[2] for e in evtr])
Xte, a_te, n_te = feats(evte, dt); p = lr.predict_proba(Xte)[:, 1]
k_te = np.array([e[5] for e in evte], float); ua = L.mu_sd(k_te, n_te)
u_mu = np.abs(p * (1 - p) * lr.coef_[0][1] / (a_te * (1 - a_te))) * ua
rng = np.random.default_rng(19); trl = sorted(tr); P = []
for m in range(200):
    mult = {}
    for u in rng.choice(trl, len(trl), replace=True): mult[u] = mult.get(u, 0) + 1
    eb = [e for e in evtr if e[0] in mult]; wts = np.array([mult[e[0]] for e in eb], float); dtb = diffs(eb, wts)
    lrb = LogisticRegression(C=1e6, max_iter=2000).fit(feats(eb, dtb)[0], [e[2] for e in eb], sample_weight=wts)
    P.append(lrb.predict_proba(feats(evte, dtb)[0])[:, 1])
u_w = np.std(P, 0, ddof=1); u_c = np.sqrt(u_mu ** 2 + u_w ** 2)
print(name, 'auc check', np.allclose(p, E['p_lr']), np.median(u_mu), np.median(u_w), np.median(u_c))
pickle.dump(dict(p=p, u_mu=u_mu, u_w=u_w, u_c=u_c), open(f'{C.OUT}/{name}_logit_unc.pkl', 'wb'))
