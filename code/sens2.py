"""One-factor sensitivity of the graph measurement function to N (mastery window), K (shrinkage) and tau (support threshold).
usage: python sens2.py {a09|a17|alg}"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
import mlib as L
from sklearn.metrics import roc_auc_score as AUC
name = sys.argv[1]
if name == 'a09': d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
elif name == 'a17': d, names = L.load_generic(C.DATA + '/full/assist2017_full.csv')
else: d, names = L.load_generic(C.DATA + '/full/algebra2005_full.csv')
K = max(names) + 1; users = sorted(set(d.user_id)); tr, te = L.split_users(users, 42)
out = []
def run(tag, val):
    ev, _ = L.build_events(d); evtr = [e for e in ev if e[0] in tr]; evte = [e for e in ev if e[0] in te]
    base = float(np.mean([e[2] for e in evtr])); W, _ = L.fit_graph(evtr); F = L.Flat(evte, K); w = F.wvec(W)
    phi, has = F.wmean(w, base=base); u = F.lpu(w)
    um = u[0] if isinstance(u, tuple) else u
    row = dict(factor=tag, value=val, edges=len(W), auc=AUC(F.y, phi), ece=float(L.ece(phi, F.y)[0]), u_mu=float(np.median(np.asarray(um)[has])))
    print(row, flush=True); out.append(row)
for N in [3, 5, 10]:
    L.N_LAST = N; run('N', N)
L.N_LAST = 5
for k in [0, 10, 50, 200]:
    L.K_SHR = k; run('K', k)
L.K_SHR = 50
for t in [10, 30, 100]:
    L.TAU = t; run('tau', t)
pickle.dump(out, open(f'{C.OUT}/{name}_sens.pkl', 'wb'))
