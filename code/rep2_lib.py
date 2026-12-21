import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
def feats(evs, dt):
    a = np.array([(e[5] + .5) / (e[6] + 1) for e in evs]); nall = np.array([e[6] for e in evs], float)
    return np.column_stack([logit(np.array([dt.get(e[1], dt['_all']) for e in evs])), logit(a), np.log1p(nall)])
def diffs(evs):
    s = {}
    for e in evs: v = s.setdefault(e[1], [0, 0]); v[0] += e[2]; v[1] += 1
    out = {t: (k + .5) / (n + 1) for t, (k, n) in s.items()}; out['_all'] = np.mean([e[2] for e in evs]); return out
def fit_lr(evs):
    dt = diffs(evs); return LogisticRegression(C=1e6, max_iter=2000).fit(feats(evs, dt), [e[2] for e in evs]), dt
