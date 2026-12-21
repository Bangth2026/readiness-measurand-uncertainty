"""Calibration conditional on the number of inputs (extension of Sec. 7.3). usage: python condcal.py {a09|a17|alg}"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C; import mlib as L
from sklearn.metrics import brier_score_loss as BS
name = sys.argv[1]
if name == 'a09': d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
elif name == 'a17': d, names = L.load_generic(C.DATA + '/full/assist2017_full.csv')
else: d, names = L.load_generic(C.DATA + '/full/algebra2005_full.csv')
K = max(names) + 1; ev, _ = L.build_events(d); users = sorted(set(d.user_id)); tr, te = L.split_users(users, 42)
evtr = [e for e in ev if e[0] in tr]; evte = [e for e in ev if e[0] in te]; base = float(np.mean([e[2] for e in evtr]))
def ninp(Fx, w): return np.bincount(Fx.ev_of, (~np.isnan(w)).astype(float), Fx.n)
trl = np.array(sorted(tr)); np.random.default_rng(7).shuffle(trl); xs, ys, ns = [], [], []
for f in np.array_split(trl, 5):
    fs = set(f.tolist()); Wf, _ = L.fit_graph([e for e in evtr if e[0] not in fs]); Ff = L.Flat([e for e in evtr if e[0] in fs], K)
    wf = Ff.wvec(Wf); p, _ = Ff.wmean(wf, base=base); xs.append(p); ys.append(Ff.y); ns.append(ninp(Ff, wf))
xs, ys, ns = map(np.concatenate, (xs, ys, ns))
W, _ = L.fit_graph(evtr); F = L.Flat(evte, K); w = F.wvec(W); phi, has = F.wmean(w, base=base); n = ninp(F, w); y = F.y
S = [(1, 6), (6, 21), (21, 10 ** 6)]
g0 = L.iso_fit(xs, ys); pg = g0.predict(phi); pc = pg.copy()
for lo, hi in S:
    mt = (ns >= lo) & (ns < hi); me = (n >= lo) & (n < hi)
    if mt.sum() > 50: pc[me] = L.iso_fit(xs[mt], ys[mt]).predict(phi[me])
m = has
R = dict(global_ece=L.ece(pg[m], y[m])[0], cond_ece=L.ece(pc[m], y[m])[0], global_brier=BS(y[m], pg[m]), cond_brier=BS(y[m], pc[m]), strata=[])
for lo, hi in S:
    me = m & (n >= lo) & (n < hi)
    R['strata'].append(dict(lo=lo, hi=hi, n=int(me.sum()), bias_global=float(pg[me].mean() - y[me].mean()), bias_cond=float(pc[me].mean() - y[me].mean()),
                            ece_global=L.ece(pg[me], y[me])[0], ece_cond=L.ece(pc[me], y[me])[0]))
print(name, R); pickle.dump(R, open(f'{C.OUT}/{name}_condcal.pkl', 'wb'))
