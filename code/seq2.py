"""Sequence estimators for revision 2: DKT ensemble (5 seeds), SAKT, optional pyKT-size DKT.
One input row per original response (multi-skill responses use their first skill; no duplicated rows).
usage: python seq2.py {a09|a17|alg} [pykt]"""
import sys, os, time, pickle, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
import mlib as L
from sklearn.metrics import roc_auc_score as AUC
torch.set_num_threads(2)
name = sys.argv[1]; PYKT = len(sys.argv) > 2
if name == 'a09': d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
elif name == 'a17': d, names = L.load_generic(C.DATA + '/full/assist2017_full.csv')
else: d, names = L.load_generic(C.DATA + '/full/algebra2005_full.csv')
G = pickle.load(open(f'{C.OUT}/{name}_graph.pkl', 'rb')); tr, te = G['tr'], G['te']
E = np.load(f'{C.OUT}/{name}_events.npz', allow_pickle=True)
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
# event positions
pos = {}
for u in te:
    if u not in seqs: continue
    for t, od in enumerate(seqs[u][2]): pos[(u, od)] = t
keys = [(u, od) for u, od in zip(E['uid'], E['order'])]
ok = np.array([k in pos and pos[k] >= 1 for k in keys])
def score(model):
    model.eval(); out = np.full(len(keys), np.nan)
    with torch.no_grad():
        for i, k in enumerate(keys):
            if not ok[i]: continue
            u, od = k; t = pos[k]; s, c, _ = seqs[u]; a = max(0, t - (Lw - 1))
            q = torch.tensor(s[a:t]).unsqueeze(0); cc = torch.tensor(c[a:t]).unsqueeze(0); qn = torch.tensor(s[a + 1:t + 1]).unsqueeze(0)
            out[i] = torch.sigmoid(model(q, cc, qn))[0, -1].item()
    return out
res = dict(ok=ok)
ch = chunks(sorted(tr))
t0 = time.time(); ens = []
for seed in range(5):
    torch.manual_seed(seed); np.random.seed(seed); m = DKT(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(8): epoch(m, opt, ch)
    ens.append(score(m)); print('DKT seed', seed, round(time.time() - t0), AUC(E['y'][ok], ens[-1][ok]), flush=True)
res['dkt_ens'] = np.stack(ens); res['dkt_train_s'] = (time.time() - t0) / 5
torch.manual_seed(0); np.random.seed(0); m = SAKT(); opt = torch.optim.Adam(m.parameters(), 1e-3); t0 = time.time()
for _ in range(8): epoch(m, opt, ch)
res['sakt'] = score(m); res['sakt_train_s'] = time.time() - t0; print('SAKT', AUC(E['y'][ok], res['sakt'][ok]), flush=True)
if PYKT:
    # pyKT-style configuration: emb/hidden 200, dropout 0.2, lr 1e-3, early stopping on validation AUC (patience 5, max 50 epochs)
    trl = np.array(sorted(tr)); np.random.default_rng(0).shuffle(trl); nv = len(trl) // 10
    chv = chunks(trl[:nv]); cht = chunks(trl[nv:])
    torch.manual_seed(0); np.random.seed(0); m = DKT(h=200, drop=0.2); opt = torch.optim.Adam(m.parameters(), 1e-3)
    best, bad, state, ep, t0 = -1, 0, None, 0, time.time()
    while ep < 50 and bad < 5:
        epoch(m, opt, cht); ep += 1; a = val_auc(m, chv)
        if a > best + 1e-4: best, bad, state = a, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else: bad += 1
        print('pykt ep', ep, round(a, 4), flush=True)
    m.load_state_dict(state); res['dkt_pykt'] = score(m); res['pykt_epochs'] = ep; res['pykt_val'] = best; res['pykt_s'] = time.time() - t0
    print('DKT pyKT', AUC(E['y'][ok], res['dkt_pykt'][ok]), flush=True)
pickle.dump(res, open(f'{C.OUT}/{name}_seq.pkl', 'wb'))
