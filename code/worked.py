"""Worked uncertainty budget for one test reading (Table 5). usage: python worked.py"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C; import mlib as L
d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
ev, _ = L.build_events(d); G = pickle.load(open(C.OUT + '/a09_graph.pkl', 'rb')); W = G['W']; tr = G['tr']; te = G['te']
E = np.load(C.OUT + '/a09_events.npz', allow_pickle=True); P = pickle.load(open(C.OUT + '/a09_post.pkl', 'rb'))
evte = [e for e in ev if e[0] in te]; assert len(evte) == len(E['y'])
evtr = [e for e in ev if e[0] in tr]
cand = [i for i, e in enumerate(evte) if sum((c, e[1]) in W for c in e[3]) == 5]
def spread(i):
    e = evte[i]; m = [L.mu_hat(k, n) for c, (k, n) in e[3].items() if (c, e[1]) in W]; return np.std(m)
pick = [i for i in cand if 'Multiplication Fractions' in str(names.get(evte[i][1], '')) and spread(i) > 0.2 and evte[i][2] == 0]
i = (pick or cand)[0]; e = evte[i]; t = e[1]
inp = [(c, k, n) for c, (k, n) in e[3].items() if (c, t) in W]
rng = np.random.default_rng(11); trl = sorted(tr); WB = []
for m in range(100):
    mult = {}
    for u in rng.choice(trl, len(trl), replace=True): mult[u] = mult.get(u, 0) + 1
    Wb, _ = L.fit_graph(evtr, mult=mult); WB.append([Wb.get((c, t), np.nan) for c, _, _ in inp])
WB = np.array(WB); uw = np.nanstd(WB, 0, ddof=1); miss = np.isnan(WB).mean(0)
w = np.array([W[(c, t)] for c, _, _ in inp]); mu = np.array([L.mu_hat(k, n) for _, k, n in inp]); umu = np.array([L.mu_sd(k, n) for _, k, n in inp])
S = w.sum(); phi = (w * mu).sum() / S; cmu = w / S; cw = (mu - phi) / S
rows = [(names.get(c, c), f'{k}/{n}', mu[j], umu[j], w[j], uw[j], miss[j], cmu[j], cmu[j] * umu[j], cmu[j] * (1 - mu[j])) for j, (c, k, n) in enumerate(inp)]
out = dict(uid=e[0], target=names.get(t, t), y=e[2], phi=phi, phi_npz=float(E['phi'][i]), phic=float(E['phic'][i]), u_mu=float(np.sqrt(((cmu * umu) ** 2).sum())),
           u_w_lpu=float(np.sqrt(((cw * uw) ** 2).sum())), u_w=float(E['u_w'][i]), u_g=float(E['u_g'][i]), u_c=float(E['u_c'][i]), ninp=int(E['ninp'][i]), rows=rows)
print(out); pickle.dump(out, open(C.OUT + '/a09_worked.pkl', 'wb'))
