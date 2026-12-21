"""Robustness of the definitional lower bound to the reference function (SAKT, pyKT DKT, single DKT seed).
No subtraction of the reference's own uncertainty is possible for single models, so values are given raw and,
for the DKT ensemble, also with subtraction. usage: python ud_robust.py"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C; import mlib as L
out = {}
for name in ['a09', 'a17', 'alg']:
    E = np.load(f'{C.OUT}/{name}_events.npz', allow_pickle=True); S = pickle.load(open(f'{C.OUT}/{name}_seq.pkl', 'rb'))
    ok = S['ok'] & E['has']; y = E['y'][ok]; uid = E['uid'][ok]
    uu = np.unique(uid); rng = np.random.default_rng(7); rng.shuffle(uu); folds = np.array_split(uu, 5)
    def cf(p):
        pc = np.zeros_like(p)
        for f in folds:
            m = np.isin(uid, f); pc[m] = L.iso_fit(p[~m], y[~m]).predict(p[m])
        return pc
    refs = {'DKT ensemble': S['dkt_ens'][:, ok].mean(0), 'DKT seed 0': S['dkt_ens'][0, ok], 'SAKT': S['sakt'][ok]}
    if 'dkt_pykt' in S: refs['DKT pyKT'] = S['dkt_pykt'][ok]
    res = {}
    for fn, val in [('phi', E['phic'][ok]), ('pfa', E['p_lrc'][ok])]:
        e_ = np.quantile(val, np.linspace(0, 1, 11)); e_[-1] += 1e-9
        for rn, p in refs.items():
            pc = cf(p); sds = []
            for lo, hi in zip(e_[:-1], e_[1:]):
                m = (val >= lo) & (val < hi)
                if m.sum() > 1: sds += [pc[m].std(ddof=1)] * int(m.sum())
            res[(fn, rn)] = float(np.median(sds))
    out[name] = res; print(name, {f'{a}|{b}': round(v, 3) for (a, b), v in res.items()}, flush=True)
pickle.dump(out, open(C.OUT + '/ud_robust.pkl', 'wb'))
