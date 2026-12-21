"""Revision-2 measurement analysis for one dataset.
usage: python run_all.py {a09|a17|alg} [n_partitions]"""
import sys, os, time, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
import mlib as L
from sklearn.metrics import roc_auc_score as AUC, brier_score_loss as BS
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr
from scipy.special import logit, expit

name = sys.argv[1]; NPART = int(sys.argv[2]) if len(sys.argv) > 2 else 20
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)
if name == 'a09': d, names = L.load_assist2009(C.DATA + '/raw/corr/skill_builder_data_corrected.csv')
elif name == 'a17': d, names = L.load_generic(C.DATA + '/full/assist2017_full.csv')
else: d, names = L.load_generic(C.DATA + '/full/algebra2005_full.csv')
K = max(names) + 1; nsk = len(names)
ev, cnt = L.build_events(d)
users = sorted(set(d.user_id))
R = dict(name=name, n_resp=len(d), n_orig=int(d.original.sum()), n_users=len(users), n_skills=nsk,
         n_multi=int((d.skills.str.len() > 1).sum()), counts=cnt)

def setup(seed):
    tr, te = L.split_users(users, seed)
    evtr = [e for e in ev if e[0] in tr]; evte = [e for e in ev if e[0] in te]
    return tr, te, evtr, evte

def crossfit_g(evtr, tr, base, mode='rescale', seed=7, score_fn=None):
    trl = np.array(sorted(tr)); np.random.default_rng(seed).shuffle(trl)
    xs, ys, us = [], [], []
    for f in np.array_split(trl, 5):
        fs = set(f.tolist())
        Wf, _ = L.fit_graph([e for e in evtr if e[0] not in fs], mode=mode)
        held = [e for e in evtr if e[0] in fs]; Ff = L.Flat(held, K)
        p, _ = Ff.wmean(Ff.wvec(Wf), base=base); xs.append(p); ys.append(Ff.y); us.append(Ff.uid)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(us)

# ================================================================ main partition
tr, te, evtr, evte = setup(42)
base = float(np.mean([e[2] for e in evtr]))
W, rr = L.fit_graph(evtr)
F = L.Flat(evte, K); w = F.wvec(W)
phi, has = F.wmean(w, base=base); y = F.y
Wu, _ = L.fit_graph(evtr, mode='uniform'); phi_u, _ = F.wmean(F.wvec(Wu), base=base)
scores = dict(phi=phi, fmax=F.fmax(w, base=base), mastery=F.mastery_only(base), crisp=F.crisp(w, float(np.median(list(W.values())))), uniform=phi_u)
r = np.array(list(rr.values()))
R.update(n_train_users=len(tr), n_test_users=len(te), n_train_ev=len(evtr), n_test_ev=F.n, n_has=int(has.sum()), pos=float(y.mean()),
         edges=len(W), density=len(W) / (nsk * (nsk - 1)), w_mean=float(np.mean(list(W.values()))), w_sd=float(np.std(list(W.values()))),
         r_q=np.percentile(r, [5, 25, 50, 75, 95]).tolist(), r_neg=float(np.mean(r < 0)), r_abs_lt_01=float(np.mean(np.abs(r) < 0.1)),
         n_inputs_lt5=float(np.mean(F.nn < 5)), base=base)
log('setup', {k: R[k] for k in ['n_test_ev', 'n_has', 'edges', 'density', 'pos']})
boot, dl, _ = L.cluster_boot(F.uid, y, scores, B=2000, pairs=[('phi', 'mastery'), ('phi', 'crisp'), ('phi', 'uniform'), ('phi', 'fmax')])
R['auc'] = boot; R['delta'] = dl
R['brier_raw'] = {k: BS(y, np.clip(s, 0, 1)) for k, s in scores.items()}; R['rho'] = {k: float(spearmanr(y, s)[0]) for k, s in scores.items()}
R['base_brier'] = BS(y, np.full_like(y, base))
# event-level bootstrap for comparison with the clustered one
rng = np.random.default_rng(5); ev_auc = [AUC(y[i], phi[i]) for i in (rng.integers(0, F.n, F.n) for _ in range(500))]
R['auc_eventboot_se'] = float(np.std(ev_auc, ddof=1))
log('auc', {k: round(v['auc'], 4) for k, v in boot.items()}, {k: (round(v['mean'], 4), [round(x, 4) for x in v['ci']]) for k, v in dl.items()})

# weight-function ablation (M1)
R['wmodes'] = {}
for mode in ['uniform', 'pos', 'sig']:
    Wm, _ = L.fit_graph(evtr, mode=mode); pm, hm = F.wmean(F.wvec(Wm), base=base)
    xs, ys, _ = crossfit_g(evtr, tr, base, mode=mode); gm = L.iso_fit(xs, ys)
    R['wmodes'][mode] = dict(edges=len(Wm), auc=AUC(y, pm), ece_raw=L.ece(np.clip(pm, 0, 1), y)[0], ece_cal=L.ece(gm.predict(pm), y)[0], brier_cal=BS(y, gm.predict(pm)))
log('wmodes', R['wmodes'])

# ================================================================ calibration
xs, ys, us = crossfit_g(evtr, tr, base); g0 = L.iso_fit(xs, ys); phic = g0.predict(phi)
R['calib'] = {}
for nm, p in [('phi_raw', np.clip(phi, 0, 1)), ('phi_cal', phic), ('mastery_raw', np.clip(scores['mastery'], 0, 1)), ('fmax_raw', np.clip(scores['fmax'], 0, 1))]:
    e, rows = L.ece(p, y)
    R['calib'][nm] = dict(ece=e, bins=rows, **L.brier_decomp(p, y), auc=AUC(y, p), ece_null=L.ece_null(p))
R['phic_range'] = [float(phic.min()), float(phic.max()), float(np.percentile(phic, 1)), float(np.percentile(phic, 99))]
# cluster-bootstrap CI of ECE
_, _, X = L.cluster_boot(F.uid, y, {'phi': phi}, B=500, seed=9, extra=lambda ii: (L.ece(np.clip(phi[ii], 0, 1), y[ii])[0], L.ece(phic[ii], y[ii])[0]))
X = np.array(X); R['ece_ci'] = dict(raw=np.percentile(X[:, 0], [2.5, 97.5]).tolist(), cal=np.percentile(X[:, 1], [2.5, 97.5]).tolist())
# calibration by strata of number of inputs (M4)
ninp = np.bincount(F.ev_of, (~np.isnan(w)).astype(float), F.n)
R['strata'] = []
for lo, hi in [(1, 3), (3, 6), (6, 11), (11, 21), (21, 10 ** 6)]:
    m = (ninp >= lo) & (ninp < hi)
    if m.sum() < 50: continue
    p = np.clip(phi[m], 0, 1); yy = y[m]
    slope = np.polyfit(p, yy, 1)[0] if p.std() > 0 else np.nan
    R['strata'].append(dict(lo=lo, hi=hi, n=int(m.sum()), mean_phi=float(p.mean()), obs=float(yy.mean()), bias=float(p.mean() - yy.mean()),
                            ece=L.ece(p, yy)[0], slope=float(slope), sd_phi=float(p.std())))
log('calib', {k: (round(v['ece'], 4), round(v['brier'], 4)) for k, v in R['calib'].items()}, R['strata'])

# ================================================================ uncertainty
# source mu: exact LPU (Phi linear in mu) and adaptive Monte Carlo
u_mu, _ = F.lpu(w)
hasw = ~np.isnan(w); ww = np.where(hasw, w, 0.0); den = np.bincount(F.ev_of, ww, F.n)
a_ = F.k + 0.5; b_ = F.nn - F.k + 0.5
def mc_mu(Mtot, block, rng, idx_events=None):
    """returns per-event u (phi), u through g0, and block-wise u estimates"""
    s1 = np.zeros(F.n); s2 = np.zeros(F.n); g1 = np.zeros(F.n); g2 = np.zeros(F.n); blocks = []
    done = 0
    while done < Mtot:
        b = min(block, Mtot - done)
        mus = rng.beta(a_[None, :].repeat(b, 0), b_[None, :].repeat(b, 0))   # b x L
        num = np.zeros((b, F.n))
        for j in range(b): num[j] = np.bincount(F.ev_of, ww * mus[j], F.n)
        p = np.where(den > 0, num / np.where(den > 0, den, 1), base)
        pc = g0.predict(p.ravel()).reshape(p.shape)
        s1 += p.sum(0); s2 += (p ** 2).sum(0); g1 += pc.sum(0); g2 += (pc ** 2).sum(0)
        blocks.append(p.std(0, ddof=1)); done += b
    M = done; u = np.sqrt(np.maximum(s2 / M - (s1 / M) ** 2, 0) * M / (M - 1)); ug = np.sqrt(np.maximum(g2 / M - (g1 / M) ** 2, 0) * M / (M - 1))
    return u, ug, np.array(blocks), s1 / M
rng = np.random.default_rng(2026)
MMU = 10000
u_mu_mc, u_mu_g, blocks, mean_mc = mc_mu(MMU, 500, rng)
blk_se = blocks.std(0, ddof=1) / np.sqrt(len(blocks))       # JCGM 101 7.9-style standard uncertainty of the MC estimate of u
rel = np.abs(u_mu - u_mu_mc)[has] / u_mu_mc[has]
R['mc_mu'] = dict(M=MMU, u_lpu_med=float(np.median(u_mu[has])), u_mc_med=float(np.median(u_mu_mc[has])), reldiff_med=float(np.median(rel)),
                  reldiff_p95=float(np.percentile(rel, 95)), mc_relse_med=float(np.median(blk_se[has] / u_mu_mc[has])),
                  theory_relse=1 / np.sqrt(2 * (MMU - 1)), center_shift_med=float(np.median(np.abs(mean_mc - phi)[has])),
                  u_through_g_med=float(np.median(u_mu_g[has])))
log('mc_mu', R['mc_mu'])
# a high-precision check on 1000 events, M = 1e5 (blocks over events subset)
sub = np.random.default_rng(3).choice(np.where(has)[0], min(1000, has.sum()), replace=False)
msk = np.isin(F.ev_of, sub); evs = F.ev_of[msk]; wws = ww[msk]; as_ = a_[msk]; bs_ = b_[msk]
s1 = np.zeros(F.n); s2 = np.zeros(F.n); Mbig = 100000; blk = 2000
for _ in range(Mbig // blk):
    mus = rng.beta(as_[None, :].repeat(blk, 0), bs_[None, :].repeat(blk, 0))
    num = np.stack([np.bincount(evs, wws * mus[j], F.n) for j in range(blk)])
    p = num / np.where(den > 0, den, 1); s1 += p.sum(0); s2 += (p ** 2).sum(0)
ub = np.sqrt(np.maximum(s2 / Mbig - (s1 / Mbig) ** 2, 0))
relb = np.abs(u_mu[sub] - ub[sub]) / ub[sub]
R['mc_mu_big'] = dict(M=Mbig, n=len(sub), reldiff_med=float(np.median(relb)), reldiff_max=float(relb.max()), theory_relse=1 / np.sqrt(2 * (Mbig - 1)))
log('mc_mu_big', R['mc_mu_big'])

# source W: cluster bootstrap of training students (structure may change)
MW = 200; trl = sorted(tr); WB = np.full((MW, len(w)), np.nan); rng = np.random.default_rng(11)
for m in range(MW):
    bs = rng.choice(trl, len(trl), replace=True); mult = {}
    for u in bs: mult[u] = mult.get(u, 0) + 1
    Wm, _ = L.fit_graph(evtr, mult=mult); WB[m] = F.wvec(Wm)
log('W bootstrap done')
P_full = np.stack([F.wmean(WB[m], base=base)[0] for m in range(MW)])
WBimp = np.where(np.isnan(WB) & hasw[None, :], w[None, :], WB); WBimp = np.where(hasw[None, :], WBimp, np.nan)   # keep structure fixed
P_fix = np.stack([F.wmean(WBimp[m], base=base)[0] for m in range(MW)])
uw_edge = np.nanstd(np.where(hasw[None, :], WB, np.nan), 0, ddof=1)
_, u_w_lpu = F.lpu(w, uw=uw_edge)
u_w_mc = P_full.std(0, ddof=1); u_w_fix = P_fix.std(0, ddof=1)
miss = (np.isnan(WB) & hasw[None, :]).any(0); newedge = (~np.isnan(WB) & ~hasw[None, :]).any(0)
ev_struct = (np.bincount(F.ev_of, (miss | newedge).astype(float), F.n) > 0)
R['mc_w'] = dict(M=MW, lpu_med=float(np.median(u_w_lpu[has])), mc_med=float(np.median(u_w_mc[has])), mc_fixed_med=float(np.median(u_w_fix[has])),
                 mc_p99=float(np.percentile(u_w_mc[has], 99)), mc_max=float(u_w_mc[has].max()),
                 frac_inputs_struct=float(np.mean((miss | newedge)[hasw | newedge])), frac_events_struct=float(np.mean(ev_struct[has])),
                 med_struct=float(np.median(u_w_mc[has & ev_struct])) if (has & ev_struct).any() else None,
                 med_nostruct=float(np.median(u_w_mc[has & ~ev_struct])) if (has & ~ev_struct).any() else None,
                 mc_relse=1 / np.sqrt(2 * (MW - 1)))
log('mc_w', R['mc_w'])
# source g: cluster bootstrap of calibration pairs by training student
ul, inv = np.unique(us, return_inverse=True); idxu = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
G = []; rng = np.random.default_rng(13)
for m in range(MW):
    ii = np.concatenate([idxu[j] for j in rng.integers(0, len(ul), len(ul))]); G.append(L.iso_fit(xs[ii], ys[ii]))
u_g = np.stack([G[m].predict(phi) for m in range(MW)]).std(0, ddof=1)
# joint MCM for the measured value
rng = np.random.default_rng(17); PC = []
for m in range(MW):
    mus = rng.beta(a_, b_); wm_ = WB[m]; hw = ~np.isnan(wm_); wv = np.where(hw, wm_, 0)
    num = np.bincount(F.ev_of, wv * mus, F.n); dn = np.bincount(F.ev_of, wv, F.n)
    PC.append(G[m].predict(np.where(dn > 0, num / np.where(dn > 0, dn, 1), base)))
PC = np.stack(PC); u_c = PC.std(0, ddof=1); lo95, hi95 = np.percentile(PC, [2.5, 97.5], axis=0)
u_wg = np.stack([F.wmean(WB[m], base=base)[0] for m in range(MW)])
R['budget'] = dict(u_mu_phi=float(np.median(u_mu[has])), u_w_phi=float(np.median(u_w_mc[has])), share_mu=float(np.mean(u_mu[has] ** 2 / (u_mu[has] ** 2 + u_w_mc[has] ** 2))),
                   u_g=float(np.median(u_g[has])), u_phic=float(np.median(u_c[has])), u_phic_mean=float(np.mean(u_c[has])), w95_phic=float(np.median((hi95 - lo95)[has])),
                   share_g=float(np.mean(u_g[has] ** 2 / np.maximum(u_c[has] ** 2, 1e-12))), frac_U010=float(np.mean(2 * u_c[has] < 0.10)), n_has=int(has.sum()))
R['u_phic_strata'] = [(lo, hi, int(((ninp >= lo) & (ninp < hi)).sum()), float(np.median(u_c[(ninp >= lo) & (ninp < hi)])), float(np.median(u_mu[(ninp >= lo) & (ninp < hi)])))
                      for lo, hi in [(1, 3), (3, 6), (6, 11), (11, 21), (21, 10 ** 6)] if ((ninp >= lo) & (ninp < hi)).sum() > 0]
log('budget', R['budget'])

# multi-hop check under the max rule (Proposition 1)
Wd = {}
for (a, b), v in W.items(): Wd.setdefault(b, {})[a] = v
changed = 0
for i, e in enumerate(evte):
    mu = {c: L.mu_hat(k, n) for c, (k, n) in e[3].items()}; ic = Wd.get(e[1], {})
    c1 = [mu[c] * ic[c] for c in mu if c in ic]
    if not c1: continue
    s1v = max(c1); s2v = s1v
    for cm in mu:
        if cm not in ic: continue
        tail = mu[cm] * ic[cm]
        for ci in mu:
            if ci != cm and ci in Wd.get(cm, {}): s2v = max(s2v, mu[ci] * Wd[cm][ci] * tail)
    changed += s2v > s1v + 1e-12
R['multihop_changed'] = int(changed)

# posterior-predictive check of the Jeffreys mastery model (M5): next response on a practised skill
pp_p, pp_y, cover, ncov = [], [], 0, 0
for uid, gg in d[d.user_id.isin(te)].groupby('user_id', sort=False):
    hist = {}; seq = {}
    for skills, yv, orig in zip(gg.skills.values, gg.correct.values, gg.original.values):
        if orig != 1 or not skills: continue
        for t in skills: seq.setdefault(t, []).append(int(yv))
    for t, s in seq.items():
        for j in range(1, len(s)):
            q = s[max(0, j - L.N_LAST):j]; k, n = sum(q), len(q)
            pp_p.append(L.mu_hat(k, n)); pp_y.append(s[j])
            if j + 5 <= len(s) and n == L.N_LAST:
                from scipy.stats import betabinom
                bb = betabinom(5, k + 0.5, n - k + 0.5); fut = sum(s[j:j + 5])
                lo_, hi_ = bb.ppf(0.025), bb.ppf(0.975); cover += (lo_ <= fut <= hi_); ncov += 1
pp_p = np.array(pp_p); pp_y = np.array(pp_y, float)
R['ppc'] = dict(n=len(pp_p), ece=L.ece(pp_p, pp_y)[0], mean_p=float(pp_p.mean()), obs=float(pp_y.mean()), coverage95=cover / max(ncov, 1), n_cov=ncov)
log('ppc', R['ppc'])

# ================================================================ PFA-type logistic measurement function (M2)
def feats(evs, dt):
    a = np.array([(e[5] + .5) / (e[6] + 1) for e in evs]); nall = np.array([e[6] for e in evs], float)
    return np.column_stack([logit(np.array([dt.get(e[1], dt['_all']) for e in evs])), logit(a), np.log1p(nall)]), a, nall
def diffs(evs):
    s = {}
    for e in evs: v = s.setdefault(e[1], [0, 0]); v[0] += e[2]; v[1] += 1
    out = {t: (k + .5) / (n + 1) for t, (k, n) in s.items()}; out['_all'] = np.mean([e[2] for e in evs]); return out
dt = diffs(evtr); Xtr, _, _ = feats(evtr, dt); Xte, a_te, n_te = feats(evte, dt)
lr = LogisticRegression(C=1e6, max_iter=2000).fit(Xtr, [e[2] for e in evtr]); p_lr = lr.predict_proba(Xte)[:, 1]
# cross-fitted calibration for the logistic function
xs2, ys2, us2 = [], [], []
for f in np.array_split(np.array(sorted(tr)), 5):
    fs = set(f.tolist()); e_in = [e for e in evtr if e[0] not in fs]; e_out = [e for e in evtr if e[0] in fs]
    dtf = diffs(e_in); lrf = LogisticRegression(C=1e6, max_iter=2000).fit(feats(e_in, dtf)[0], [e[2] for e in e_in])
    xs2.append(lrf.predict_proba(feats(e_out, dtf)[0])[:, 1]); ys2.append([e[2] for e in e_out]); us2.append([e[0] for e in e_out])
xs2 = np.concatenate(xs2); ys2 = np.concatenate(ys2); us2 = np.concatenate(us2); g_lr = L.iso_fit(xs2, ys2); p_lrc = g_lr.predict(p_lr)
# uncertainty: input a_s (Jeffreys), parameters + difficulty (bootstrap of training students), calibration (bootstrap)
beta = lr.coef_[0]; dl_da = beta[1] / (a_te * (1 - a_te)); ua = L.mu_sd(np.array([e[5] for e in evte], float), n_te)
u_lr_in = np.abs(p_lr * (1 - p_lr) * dl_da) * ua
rng = np.random.default_rng(19); PP = []; PPc = []
ul2, inv2 = np.unique(us2, return_inverse=True); idx2 = np.split(np.argsort(inv2, kind='stable'), np.cumsum(np.bincount(inv2))[:-1])
trl = sorted(tr)
for m in range(MW):
    mult = {}
    for u in rng.choice(trl, len(trl), replace=True): mult[u] = mult.get(u, 0) + 1
    eb = [e for e in evtr if e[0] in mult]; wts = np.array([mult[e[0]] for e in eb], float)
    dtb = diffs(eb); lrb = LogisticRegression(C=1e6, max_iter=2000).fit(feats(eb, dtb)[0], [e[2] for e in eb], sample_weight=wts)
    a_s = rng.beta(np.array([e[5] for e in evte]) + .5, n_te - np.array([e[5] for e in evte]) + .5)
    Xb = feats(evte, dtb)[0]; Xb[:, 1] = logit(np.clip(a_s, 1e-6, 1 - 1e-6))
    pb = lrb.predict_proba(Xb)[:, 1]; PP.append(pb)
    ii = np.concatenate([idx2[j] for j in rng.integers(0, len(ul2), len(ul2))]); PPc.append(L.iso_fit(xs2[ii], ys2[ii]).predict(pb))
PP = np.stack(PP); PPc = np.stack(PPc)
R['pfa'] = dict(coef=beta.tolist(), auc=AUC(y, p_lr), auc_cal=AUC(y, p_lrc), ece_raw=L.ece(p_lr, y)[0], ece_cal=L.ece(p_lrc, y)[0],
                brier_raw=BS(y, p_lr), brier_cal=BS(y, p_lrc), u_in_lpu=float(np.median(u_lr_in)), u_raw_mc=float(np.median(PP.std(0, ddof=1))),
                u_cal_mc=float(np.median(PPc.std(0, ddof=1))))
pb_boot, pdl, _ = L.cluster_boot(F.uid, y, {'pfa': p_lr, 'phi': phi}, B=1000, seed=21, pairs=[('pfa', 'phi')])
R['pfa']['ci'] = pb_boot['pfa']['ci']; R['pfa']['delta_vs_phi'] = pdl[('pfa', 'phi')]
log('pfa', R['pfa'])

# save per-event arrays for the sequence-model / model-uncertainty step
np.savez(f'{C.OUT}/{name}_events.npz', uid=F.uid, order=np.array([e[4] for e in evte]), y=y, phi=phi, phic=phic, has=has, u_mu=u_mu,
         u_w=u_w_mc, u_g=u_g, u_c=u_c, ninp=ninp, p_lr=p_lr, p_lrc=p_lrc, u_lr=PPc.std(0, ddof=1))
pickle.dump(dict(W=W, names=names, tr=tr, te=te), open(f'{C.OUT}/{name}_graph.pkl', 'wb'))
pickle.dump(R, open(f'{C.OUT}/{name}_R.pkl', 'wb'))
log('main done')

# ================================================================ repeatability of all characteristics (M6)
REP = []
for seed in range(100, 100 + NPART):
    tr_, te_, etr, ete = setup(seed); b0 = float(np.mean([e[2] for e in etr]))
    W_, _ = L.fit_graph(etr); F_ = L.Flat(ete, K); w_ = F_.wvec(W_); p_, h_ = F_.wmean(w_, base=b0)
    xs_, ys_, us_ = crossfit_g(etr, tr_, b0); g_ = L.iso_fit(xs_, ys_); pc_ = g_.predict(p_)
    um_, _ = F_.lpu(w_)
    rng = np.random.default_rng(seed); trl_ = sorted(tr_); Mr = 30; PCr = []; PWr = []
    ul_, inv_ = np.unique(us_, return_inverse=True); ix_ = np.split(np.argsort(inv_, kind='stable'), np.cumsum(np.bincount(inv_))[:-1])
    for m in range(Mr):
        mult = {}
        for u in rng.choice(trl_, len(trl_), replace=True): mult[u] = mult.get(u, 0) + 1
        wb_ = F_.wvec(L.fit_graph(etr, mult=mult)[0]); PWr.append(F_.wmean(wb_, base=b0)[0])
        mus = rng.beta(F_.k + .5, F_.nn - F_.k + .5); hw = ~np.isnan(wb_); wv = np.where(hw, wb_, 0)
        num = np.bincount(F_.ev_of, wv * mus, F_.n); dn = np.bincount(F_.ev_of, wv, F_.n)
        ii = np.concatenate([ix_[j] for j in rng.integers(0, len(ul_), len(ul_))]); gm_ = L.iso_fit(xs_[ii], ys_[ii])
        PCr.append(gm_.predict(np.where(dn > 0, num / np.where(dn > 0, dn, 1), b0)))
    uw_ = np.stack(PWr).std(0, ddof=1); uc_ = np.stack(PCr).std(0, ddof=1)
    REP.append(dict(seed=seed, auc=AUC(F_.y, p_), d_mo=AUC(F_.y, p_) - AUC(F_.y, F_.mastery_only(b0)), ece_raw=L.ece(np.clip(p_, 0, 1), F_.y)[0],
                    ece_cal=L.ece(pc_, F_.y)[0], brier_cal=BS(F_.y, pc_), u_mu=float(np.median(um_[h_])), u_w=float(np.median(uw_[h_])),
                    share_mu=float(np.mean(um_[h_] ** 2 / (um_[h_] ** 2 + uw_[h_] ** 2))), u_phic=float(np.median(uc_[h_]))))
    log('rep', REP[-1])
R['repeat'] = REP
pickle.dump(R, open(f'{C.OUT}/{name}_R.pkl', 'wb'))
log('all done')
