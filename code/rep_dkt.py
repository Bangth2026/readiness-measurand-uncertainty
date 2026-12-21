"""Review R6 [e]: DKT ensemble and the definitional component over repeated learner partitions.
For each partition seed: graph indication and cross-fitted calibration, Rasch-type logistic, DKT ensemble (3 networks)
and two half-sample DKT references (2 networks each) stacked with the measured value, Eq. (10).
usage: python rep_dkt.py {a09|a17|alg} SEED0 NPART"""
import sys, os, time, pickle, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
import mlib as L
from sklearn.metrics import roc_auc_score as AUC
torch.set_num_threads(2)
name = sys.argv[1]; S0 = int(sys.argv[2]); NP = int(sys.argv[3])
if name == 'a09': d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
elif name == 'a17': d, names = L.load_generic(C.DATA + '/full/assist2017_full.csv')
else: d, names = L.load_generic(C.DATA + '/full/algebra2005_full.csv')
ev, _ = L.build_events(d); users = sorted(set(d.user_id)); K0 = max(names) + 1
d = d[(d.original == 1) & (d.skills.str.len() > 0)]
K = max(names) + 1; Lw = 200
seqs = {}
for uid, g in d.groupby('user_id', sort=False):
    seqs[uid] = (np.array([s[0] for s in g.skills.values]), g.correct.values.astype(int), g.order.values)

class DKT(nn.Module):
    def __init__(s, h=64, drop=0.0):
        super().__init__(); s.emb = nn.Embedding(2 * K, h); s.rnn = nn.LSTM(h, h, batch_first=True); s.dp = nn.Dropout(drop); s.out = nn.Linear(h, K)
    def forward(s, q, c, qn):
        h, _ = s.rnn(s.emb(q + K * c)); return s.out(s.dp(h)).gather(2, qn.unsqueeze(2)).squeeze(2)
class SAKT(nn.Module):
    def __init__(s, dm=64):
        super().__init__(); s.ie = nn.Embedding(2 * K, dm); s.qe = nn.Embedding(K, dm); s.pe = nn.Embedding(Lw, dm)
        s.att = nn.MultiheadAttention(dm, 4, batch_first=True, dropout=0.1); s.ln1 = nn.LayerNorm(dm)
        s.ff = nn.Sequential(nn.Linear(dm, dm), nn.ReLU(), nn.Linear(dm, dm)); s.ln2 = nn.LayerNorm(dm); s.out = nn.Linear(dm, 1)
    def forward(s, q, c, qn):
        T = q.shape[1]; kv = s.ie(q + K * c) + s.pe(torch.arange(T).unsqueeze(0)); qq = s.qe(qn)
        a, _ = s.att(qq, kv, kv, attn_mask=torch.triu(torch.ones(T, T, dtype=torch.bool), 1)); a = s.ln1(a + qq)
        return s.out(s.ln2(s.ff(a) + a)).squeeze(2)

def chunks(uids):
    out = []
    for u in uids:
        s, c, _ = seqs.get(u, (np.array([]),) * 3)
        for a in range(0, len(s), Lw):
            if len(s[a:a + Lw]) >= 2: out.append((s[a:a + Lw], c[a:a + Lw]))
    return out
def batches(ch, bs=64, shuffle=True):
    idx = np.random.permutation(len(ch)) if shuffle else np.arange(len(ch))
    for a in range(0, len(idx), bs):
        b = [ch[i] for i in idx[a:a + bs]]; T = max(len(x[0]) for x in b) - 1
        q = np.zeros((len(b), T), int); c = np.zeros_like(q); qn = np.zeros_like(q); yn = np.zeros((len(b), T)); m = np.zeros_like(yn)
        for i, (s, cc) in enumerate(b):
            n = len(s) - 1; q[i, :n] = s[:-1]; c[i, :n] = cc[:-1]; qn[i, :n] = s[1:]; yn[i, :n] = cc[1:]; m[i, :n] = 1
        yield [torch.tensor(x) for x in (q, c, qn)] + [torch.tensor(yn, dtype=torch.float32), torch.tensor(m, dtype=torch.float32)]
def epoch(model, opt, ch):
    model.train()
    for q, c, qn, yn, m in batches(ch):
        lo = model(q, c, qn); loss = (nn.functional.binary_cross_entropy_with_logits(lo, yn, reduction='none') * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); opt.step()
def val_auc(model, ch):
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for q, c, qn, yn, m in batches(ch, shuffle=False):
            p = torch.sigmoid(model(q, c, qn)); P.append(p[m > 0].numpy()); Y.append(yn[m > 0].numpy())
    return AUC(np.concatenate(Y), np.concatenate(P))

from sklearn.linear_model import LogisticRegression
from scipy.special import logit
import rep2_lib as RL
cl = lambda p: logit(np.clip(p, 1e-4, 1 - 1e-4))
def train_score(trl, seeds, keys, pos, ok):
    ch = chunks(sorted(trl)); ens = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); m = DKT(); opt = torch.optim.Adam(m.parameters(), 1e-3)
        for _ in range(8): epoch(m, opt, ch)
        m.eval(); out = np.full(len(keys), np.nan)
        with torch.no_grad():
            for i, k in enumerate(keys):
                if not ok[i]: continue
                u, od = k; t = pos[k]; s, c, _ = seqs[u]; a = max(0, t - (Lw - 1))
                q = torch.tensor(s[a:t]).unsqueeze(0); cc = torch.tensor(c[a:t]).unsqueeze(0); qn = torch.tensor(s[a + 1:t + 1]).unsqueeze(0)
                out[i] = torch.sigmoid(m(q, cc, qn))[0, -1].item()
        ens.append(out)
    return np.mean(ens, 0)
out = []
for seed in range(S0, S0 + NP):
    t0 = time.time()
    tr, te = L.split_users(users, seed); evtr = [e for e in ev if e[0] in tr]; evte = [e for e in ev if e[0] in te]
    base = float(np.mean([e[2] for e in evtr])); W, _ = L.fit_graph(evtr); F = L.Flat(evte, K0); y = F.y; uid = F.uid
    phi, has = F.wmean(F.wvec(W), base=base)
    lr, dt = RL.fit_lr(evtr); plr = lr.predict_proba(RL.feats(evte, dt))[:, 1]
    pos = {}
    for u in te:
        if u not in seqs: continue
        for t, od in enumerate(seqs[u][2]): pos[(u, od)] = t
    keys = [(e[0], e[4]) for e in evte]
    ok = np.array([k in pos and pos[k] >= 1 for k in keys]) & np.asarray(has, bool)
    uu = np.unique(uid[ok]); rng = np.random.default_rng(7); rng.shuffle(uu); folds = np.array_split(uu, 5)
    def cf_iso(p):
        o = np.zeros_like(p)
        for f in folds:
            m = np.isin(uid[ok], f); o[m] = L.iso_fit(p[~m], y[ok][~m]).predict(p[m])
        return o
    def cf_stack(p, v):
        X = np.column_stack([cl(p), cl(v), cl(p) * cl(v)]); o = np.zeros_like(p)
        for f in folds:
            m = np.isin(uid[ok], f); o[m] = LogisticRegression(C=1.0, max_iter=1000).fit(X[~m], y[ok][~m]).predict_proba(X[m])[:, 1]
        return o
    dkt = train_score(tr, range(3), keys, pos, ok)
    trl = np.array(sorted(tr)); np.random.default_rng(123).shuffle(trl); hA, hB = np.array_split(trl, 2)
    A = train_score(hA.tolist(), [100, 101], keys, pos, ok); B = train_score(hB.tolist(), [100, 101], keys, pos, ok)
    yo = y[ok]; phic = cf_iso(phi[ok]); r = dict(seed=seed, n=int(ok.sum()), auc_phi=AUC(yo, phi[ok]), auc_lr=AUC(yo, plr[ok]), auc_dkt=AUC(yo, dkt[ok]))
    for fn, val in (('graph', phic), ('logistic', plr[ok])):
        e_ = np.unique(np.quantile(val, np.linspace(0, 1, 11))); e_[-1] += 1e-9
        sA = cf_stack(A[ok], val); sB = cf_stack(B[ok], val); uD = np.zeros_like(val); sl = []
        for lo, hi in zip(e_[:-1], e_[1:]):
            m = (val >= lo) & (val < hi)
            if m.sum() < 30: continue
            uD[m] = np.sqrt(max(np.cov(sA[m], sB[m])[0, 1], 0))
            X = np.column_stack([np.ones(m.sum()), 0.5 * (sA[m] + sB[m])]); sl.append(np.linalg.lstsq(X, yo[m], rcond=None)[0][1])
        r['uD_' + fn] = float(np.median(uD)); r['slope_' + fn] = float(np.median(sl))
    r['sec'] = round(time.time() - t0); out.append(r); print(r, flush=True)
    pickle.dump(out, open(f'{C.OUT}/{name}_repdkt_{S0}.pkl', 'wb'))
