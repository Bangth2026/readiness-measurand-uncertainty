"""Revision 5 (review R3, item A): uncertainty about the measurand given the reading.
Eq. (10) estimates only Var(E[R|I] | Phi_c); the remaining term E[Var(R|I) | Phi_c] is approximated by the input
component u_mu, giving u_R^2 = u_D^2 + u_mu^2 + u_W^2 + u_g^2,
with the three reading components evaluated at the measured value (propagated through g), i.e. u_R^2 = u_D^2 + u_c^2.
The version without u_mu, (u_D^2 + u_W^2 + u_g^2)^1/2, is reported as a lower bound.
usage: python post5.py {a09|a17|alg}   (needs {name}_post3.pkl, {name}_logit_unc.pkl, {name}_events.npz, {name}_seq.pkl)"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
name = sys.argv[1]
E = np.load(f'{C.OUT}/{name}_events.npz', allow_pickle=True); S = pickle.load(open(f'{C.OUT}/{name}_seq.pkl', 'rb'))
P = pickle.load(open(f'{C.OUT}/{name}_post3.pkl', 'rb')); LG = pickle.load(open(f'{C.OUT}/{name}_logit_unc.pkl', 'rb'))
ok = S['ok'] & E['has']; n = int(ok.sum())
comp = {'graph': (E['u_mu'][ok], E['u_w'][ok], E['u_g'][ok], E['u_c'][ok]),
        'logistic': (LG['u_mu'][ok], LG['u_w'][ok], np.zeros(n), LG['u_c'][ok])}
R = {}
for fn, (umu, uw, ug, uc) in comp.items():
    uD = P[fn]['per_event']['uD']
    lb = np.sqrt(uD**2 + uw**2 + ug**2); full = np.sqrt(uD**2 + uc**2)
    R[fn] = dict(u_mu=float(np.median(umu)), u_W=float(np.median(uw)), u_g=float(np.median(ug)), u_c=float(np.median(uc)),
                 u_D=float(np.median(uD)), uR_lb=float(np.median(lb)), UR_lb=float(np.median(2*lb)),
                 uR=float(np.median(full)), UR=float(np.median(2*full)),
                 share_D=float(np.mean(uD**2/np.maximum(full**2,1e-12))), share_c=float(np.mean(uc**2/np.maximum(full**2,1e-12))),
                 f010_lb=float(np.mean(2*lb<0.10)), f020_lb=float(np.mean(2*lb<0.20)),
                 f010=float(np.mean(2*full<0.10)), f020=float(np.mean(2*full<0.20)), f030=float(np.mean(2*full<0.30)),
                 ratio_D_c=float(np.median(uD)/np.median(uc)))
    R[fn]['per_event'] = dict(uR=full, uR_lb=lb)
    print(name, fn, {k: round(v,4) for k,v in R[fn].items() if k!='per_event'})
pickle.dump(R, open(f'{C.OUT}/{name}_post5.pkl','wb'))
