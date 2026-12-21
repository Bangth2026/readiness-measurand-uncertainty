"""Measurement library (revision 2).
Data model: one record per response (user, order, skills[list], correct, original).
Events: first EXPOSURE of a learner to a skill that is an original, single-skill response.
Mastery input: Jeffreys posterior mean of the last N original responses on each practised skill.
"""
import numpy as np, pandas as pd
from collections import defaultdict, deque

N_LAST = 5
TAU = 30
K_SHR = 50


# ---------------------------------------------------------------- loading
def load_assist2009(path):
    d = pd.read_csv(path, encoding='latin1', low_memory=False,
                    usecols=['order_id', 'user_id', 'skill_id', 'skill_name', 'original', 'correct'])
    names = d.dropna(subset=['skill_id']).drop_duplicates('skill_id').set_index('skill_id').skill_name.to_dict()
    g = d.groupby('order_id', sort=False).agg(user_id=('user_id', 'first'), correct=('correct', 'first'),
                                              original=('original', 'first'),
                                              skills=('skill_id', lambda s: sorted(set(int(x) for x in s.dropna()))))
    g = g.reset_index().rename(columns={'order_id': 'order'})
    g = g.sort_values(['user_id', 'order'], kind='mergesort').reset_index(drop=True)
    return g[['user_id', 'order', 'skills', 'correct', 'original']], {int(k): v for k, v in names.items()}


def load_generic(path, sep='~~'):
    d = pd.read_csv(path, low_memory=False)
    d['skills'] = d.skills.fillna('').astype(str)
    allk = sorted({s for x in d.skills for s in x.split(sep) if s and s != 'noskill'})
    code = {s: i for i, s in enumerate(allk)}
    d['skills'] = [sorted({code[s] for s in x.split(sep) if s in code}) for x in d.skills]
    d['correct'] = (d.correct >= 1).astype(int)
    d = d.sort_values(['user_id', 'order'], kind='mergesort').reset_index(drop=True)
    return d[['user_id', 'order', 'skills', 'correct', 'original']], {v: k for k, v in code.items()}


# ---------------------------------------------------------------- events
def build_events(d):
    """returns list of events (uid, t, y, prac{c:(k,n)}) and counts dict.
    Old rule (EAAI/first submission): first original response on t in data restricted to original rows.
    New rule: t must not have been seen in ANY earlier response (scaffold or multi-skill)."""
    ev = []; cnt = dict(new=0, old_only=0, multi_first=0)
    for uid, g in d.groupby('user_id', sort=False):
        hist = {}; seen = set(); seen_orig = set(); kall = nall = 0
        for skills, y, orig, od in zip(g.skills.values, g.correct.values, g.original.values, g.order.values):
            if not skills:
                continue
            if orig == 1:
                for t in skills:
                    if t not in seen_orig:
                        seen_orig.add(t)
                        if len(skills) == 1 and t not in seen:
                            ev.append((uid, t, int(y), {c: (int(sum(q)), len(q)) for c, q in hist.items()}, od, kall, nall)); cnt['new'] += 1
                        elif len(skills) == 1:
                            cnt['old_only'] += 1
                        else:
                            cnt['multi_first'] += 1
                for t in skills:
                    hist.setdefault(t, deque(maxlen=N_LAST)).append(int(y))
                kall += int(y); nall += 1
            seen.update(skills)
    return ev, cnt


def split_users(users, seed, frac=0.7):
    rng = np.random.default_rng(seed); u = np.array(sorted(users)); rng.shuffle(u)
    n = int(round(frac * len(u))); return set(u[:n].tolist()), set(u[n:].tolist())


def mu_hat(k, n):
    return (k + 0.5) / (n + 1.0)


def mu_sd(k, n):
    a = k + 0.5; b = n - k + 0.5
    return np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))


# ---------------------------------------------------------------- graph
def pair_stats(events, mult=None):
    """sufficient statistics per pair for weighted Pearson: n, sx, sy, sxx, syy, sxy"""
    S = {}
    for e in events:
        uid, cj, y, prac = e[0], e[1], e[2], e[3]
        m = 1 if mult is None else mult.get(uid, 0)
        if m == 0: continue
        for ci, (k, n) in prac.items():
            x = (k + 0.5) / (n + 1.0); v = S.get((ci, cj))
            if v is None: v = S[(ci, cj)] = [0.0] * 6
            v[0] += m; v[1] += m * x; v[2] += m * y; v[3] += m * x * x; v[4] += m * y; v[5] += m * x * y
    return S


def fit_graph(events, mult=None, mode='rescale'):
    S = pair_stats(events, mult)
    raw, sup, rr = {}, {}, {}
    for key, (n, sx, sy, sxx, syy, sxy) in S.items():
        if n < TAU: continue
        vx = sxx / n - (sx / n) ** 2; vy = syy / n - (sy / n) ** 2
        r = 0.0 if vx <= 1e-12 or vy <= 1e-12 else (sxy / n - sx * sy / n ** 2) / np.sqrt(vx * vy)
        rr[key] = r; sup[key] = n
    if not rr: return {}, {}
    if mode in ('rescale', 'uniform'):
        raw = {k: (r + 1) / 2 for k, r in rr.items()}
        nbar = sum(raw[k] * sup[k] for k in raw) / sum(sup.values())
        W = {k: (sup[k] * raw[k] + K_SHR * nbar) / (sup[k] + K_SHR) for k in raw}
        if mode == 'uniform': W = {k: 1.0 for k in W}
    elif mode == 'pos':            # shrunk correlation, negative part set to zero (edge removed)
        rbar = sum(rr[k] * sup[k] for k in rr) / sum(sup.values())
        W = {k: max((sup[k] * rr[k] + K_SHR * rbar) / (sup[k] + K_SHR), 0.0) for k in rr}
        W = {k: v for k, v in W.items() if v > 0}
    elif mode == 'sig':            # only positive correlations significant at one-sided 5 %, weight r
        W = {k: r for k, r in rr.items() if r > 0 and r * np.sqrt(sup[k] - 2) / np.sqrt(max(1 - r * r, 1e-9)) > 1.645}
    return W, rr


# ---------------------------------------------------------------- vectorised scoring
class Flat:
    """flattened representation of events' inputs for vectorised evaluation"""
    def __init__(self, events, nskill):
        self.n = len(events); self.K = nskill
        ptr = [0]; ci = []; k = []; nn = []; tgt = []; y = []; uid = []
        for e in events:
            uid.append(e[0]); tgt.append(e[1]); y.append(e[2])
            for c, (a, b) in e[3].items():
                ci.append(c); k.append(a); nn.append(b)
            ptr.append(len(ci))
        self.ptr = np.array(ptr); self.ci = np.array(ci, int); self.k = np.array(k, float); self.nn = np.array(nn, float)
        self.tgt = np.array(tgt, int); self.y = np.array(y, float); self.uid = np.array(uid)
        self.ev_of = np.repeat(np.arange(self.n), np.diff(self.ptr))
        self.tj = self.tgt[self.ev_of]
        self.mu = mu_hat(self.k, self.nn); self.umu = mu_sd(self.k, self.nn)
        self.npr = np.diff(self.ptr)

    def wvec(self, W):
        M = np.full((self.K, self.K), np.nan)
        for (a, b), v in W.items(): M[a, b] = v
        return M[self.ci, self.tj]

    def wmean(self, w, mu=None, base=0.5):
        mu = self.mu if mu is None else mu
        has = ~np.isnan(w); ww = np.where(has, w, 0.0)
        num = np.bincount(self.ev_of, ww * mu, self.n); den = np.bincount(self.ev_of, ww, self.n)
        out = np.where(den > 0, num / np.where(den > 0, den, 1), base)
        return out, den > 0

    def fmax(self, w, mu=None, base=0.5):
        mu = self.mu if mu is None else mu
        v = np.where(np.isnan(w), -1, w * mu)
        out = np.full(self.n, -1.0); np.maximum.at(out, self.ev_of, v)
        return np.where(out >= 0, out, base)

    def mastery_only(self, base=0.5):
        s = np.bincount(self.ev_of, self.mu, self.n)
        return np.where(self.npr > 0, s / np.maximum(self.npr, 1), base)

    def crisp(self, w, theta):
        v = (~np.isnan(w)) & (np.nan_to_num(w) >= theta) & (self.mu >= 0.5)
        return (np.bincount(self.ev_of, v.astype(float), self.n) > 0).astype(float)

    def lpu(self, w, Cw=None, uw=None):
        """u(Phi) from mastery inputs (exact: Phi linear in mu) and from weights (first order).
        uw: per-input standard uncertainty of weight (diag); returns u_mu, u_w"""
        has = ~np.isnan(w); ww = np.where(has, w, 0.0)
        den = np.bincount(self.ev_of, ww, self.n); phi, _ = self.wmean(w)
        dd = np.where(den > 0, den, 1)[self.ev_of]
        c_mu = ww / dd
        u_mu = np.sqrt(np.bincount(self.ev_of, (c_mu * self.umu) ** 2, self.n))
        u_w = None
        if uw is not None:
            c_w = np.where(has, (self.mu - phi[self.ev_of]) / dd, 0.0)
            u_w = np.sqrt(np.bincount(self.ev_of, (c_w * np.nan_to_num(uw)) ** 2, self.n))
        return u_mu, u_w


# ---------------------------------------------------------------- metrics
from sklearn.metrics import roc_auc_score


def ece(p, y, nb=10):
    e_ = np.quantile(p, np.linspace(0, 1, nb + 1)); e_[-1] += 1e-9; e = 0; rows = []
    for lo, hi in zip(e_[:-1], e_[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            e += m.mean() * abs(p[m].mean() - y[m].mean()); rows.append((p[m].mean(), y[m].mean(), int(m.sum())))
    return e, rows


def brier_decomp(p, y, nb=10):
    """Murphy terms on equal-frequency bins plus the within-bin residual (Stephenson et al. 2008)"""
    ob = y.mean(); e_ = np.quantile(p, np.linspace(0, 1, nb + 1)); e_[-1] += 1e-9; rel = res = 0
    for lo, hi in zip(e_[:-1], e_[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rel += m.mean() * (p[m].mean() - y[m].mean()) ** 2; res += m.mean() * (y[m].mean() - ob) ** 2
    bs = np.mean((p - y) ** 2)
    return dict(brier=bs, rel=rel, res=res, unc=ob * (1 - ob), within=bs - (rel - res + ob * (1 - ob)))


def ece_null(p, nb=10, R=200, seed=0):
    """expected ECE of a perfectly calibrated reading with the same values (finite-sample bias floor)"""
    rng = np.random.default_rng(seed)
    return float(np.mean([ece(p, (rng.random(len(p)) < p).astype(float), nb)[0] for _ in range(R)]))


def cluster_boot(uid, y, scores, B=2000, seed=1, pairs=(), extra=None):
    """student-level bootstrap. scores: dict name->array. returns CIs for AUC and paired deltas"""
    rng = np.random.default_rng(seed)
    users, inv = np.unique(uid, return_inverse=True)
    idx_by_u = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
    A = {k: [] for k in scores}; D = {p: [] for p in pairs}; X = []
    for b in range(B):
        pick = rng.integers(0, len(users), len(users)); ii = np.concatenate([idx_by_u[j] for j in pick])
        a = {k: roc_auc_score(y[ii], s[ii]) for k, s in scores.items()}
        for k in scores: A[k].append(a[k])
        for p in pairs: D[p].append(a[p[0]] - a[p[1]])
        if extra is not None: X.append(extra(ii))
    out = {k: dict(auc=roc_auc_score(y, s), ci=np.percentile(A[k], [2.5, 97.5]).tolist(), se=float(np.std(A[k], ddof=1))) for k, s in scores.items()}
    dl = {p: dict(mean=float(np.mean(v)), ci=np.percentile(v, [2.5, 97.5]).tolist(), p_one_sided=float(np.mean(np.array(v) <= 0))) for p, v in D.items()}
    return out, dl, X


def iso_fit(x, y):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(x, y)
