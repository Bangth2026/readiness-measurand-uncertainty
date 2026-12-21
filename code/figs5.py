"""Figures for revision 5. usage: python figs5.py"""
import sys, os, pickle, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O = C.OUT + '/'; F = C.FIG + '/'
DS = [('a09', 'ASSISTments 2009'), ('a17', 'ASSISTments 2017'), ('alg', 'Algebra 2005-2006')]
R = {n: pickle.load(open(O + n + '_R.pkl', 'rb')) for n, _ in DS}; P = {n: pickle.load(open(O + n + '_post.pkl', 'rb')) for n, _ in DS}; P3 = {n: pickle.load(open(O + n + '_post3.pkl', 'rb')) for n, _ in DS}
COL = ['#1f4e79', '#c55a11', '#548235']
# ---------------- Fig 1: measurement model
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis('off')
def box(x, y, w, h, t, fc='#eef3f8'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4', fc=fc, ec='#1f4e79', lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center')
def arr(x1, y1, x2, y2, c='#333', ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=0.8, color=c, linestyle=ls))
box(0.5, 30, 17, 11, 'Interaction log of\nlearner s\n(finite observations)')
box(0.5, 6, 17, 11, 'Training learners\n(student-level\nbootstrap)')
box(22, 30, 19, 11, 'Input quantities $\\mu_i$\nJeffreys posterior mean\nsource: $u_\\mu$')
box(22, 6, 19, 11, 'Parameters of $f$\n(graph weights, logistic\ncoefficients, DKT weights)\nsource: $u_W$')
box(45.5, 18, 16, 11, 'Measurement\nfunction $f$\nindication $\\Phi$')
box(66, 18, 15, 11, 'Calibration\n$\\Phi_c=g(\\Phi)$\nsource: $u_g$')
box(85.5, 18, 14, 11, 'Measured value $\\Phi_c$\nreading: $U=2u_c$', fc='#fbe5d6')
box(66, 36, 33.5, 8.5, 'Definitional component $u_D$: dispersion of $R(s,t)$\namong learners with the same $\\Phi_c$', fc='#fff2cc')
box(82.5, 3, 17, 10, 'About the measurand:\n$U_R=2\\,(u_D^2+u_c^2)^{1/2}$', fc='#fbe5d6')
box(45.5, 3, 33, 9, 'Measurand $R(s,t)=P(Y_{s,t}=1\\mid\\theta_s,t)$\nreference: outcome frequencies (aggregate only)', fc='#f2f2f2')
arr(18, 35.5, 22, 35.5); arr(18, 11.5, 22, 11.5); arr(41.5, 35, 45.5, 26); arr(41.5, 12, 45.5, 21)
arr(62, 23.5, 66, 23.5); arr(81.5, 23.5, 85.5, 23.5); arr(83.3, 36, 83.3, 13.5); arr(92.5, 18, 92.5, 13)
arr(63, 12, 73.5, 18, c='#777', ls='--')
fig.tight_layout(); fig.savefig(F + 'fig1_model.png', dpi=300); plt.close(fig)
plt.rcParams.update({'font.size': 9})
# ---------------- Fig 2: reliability diagram (a09)
fig, ax = plt.subplots(figsize=(4.6, 4.2)); c = R['a09']['calib']
for k, lab, col, mk in [('phi_raw', 'Raw indication $\\Phi$', COL[1], 'o'), ('phi_cal', 'Calibrated $\\Phi_c$', COL[0], 's')]:
    b = np.array(c[k]['bins']); ax.plot(b[:, 0], b[:, 1], marker=mk, color=col, label=f"{lab} (ECE {c[k]['ece']:.3f})", lw=1)
ax.plot([0, 1], [0, 1], ':', color='grey', lw=0.8, label='Identity')
lo, hi = R['a09']['phic_range'][:2]; ax.axvspan(lo, hi, color=COL[0], alpha=0.07, label=f'Range of $\\Phi_c$ ({lo:.2f}-{hi:.2f})')
ax.set_xlabel('Mean value in bin'); ax.set_ylabel('Observed proportion correct'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(F + 'fig2_reliability.png', dpi=300); plt.close(fig)
# ---------------- Fig 3: u(Phi_c) by number of inputs
fig, ax = plt.subplots(figsize=(5.2, 3.6)); labs = ['1-2', '3-5', '6-10', '11-20', '>20']
for (n, nm), col in zip(DS, COL):
    s = R[n]['u_phic_strata']; ax.plot(range(len(s)), [r[3] for r in s], marker='o', color=col, label=nm)
ax.axhline(0.05, color='grey', ls=':', lw=0.8); ax.text(4, 0.053, 'U = 0.10', fontsize=7, ha='right', color='grey')
ax.set_xticks(range(5)); ax.set_xticklabels(labs); ax.set_xlabel('Number of input quantities (practised skills with an edge into t)')
ax.set_ylabel('Median $u_c(\\Phi_c)$'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(F + 'fig4_uncertainty.png', dpi=300); plt.close(fig)
# ---------------- Fig 5 (file fig5_budget.png): budgets with definitional component
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
for ax, (n, nm) in zip(axs, DS):
    p = P3[n]; names = ['Graph $\\Phi_c$', 'Rasch-type', 'DKT ens.']
    uc = [p['graph']['u_c'], p['logistic']['u_c'], P[n]['dkt']['u_c']]; ud = [p['graph']['uD_stack'], p['logistic']['uD_stack']]
    x = np.arange(3); ax.bar(x - 0.18, uc, 0.36, color=COL[0], label='$u_c$ (reading)'); ax.bar(x[:2] + 0.18, ud, 0.36, color='#bf9000', label='$u_D$ (lower bound)')
    ax.set_xlim(-0.6, 2.6); ax.text(2 + 0.2, 0.004, 'reference (no $u_D$)', ha='center', va='bottom', fontsize=6, color='#7f6000', rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7); ax.set_title(nm, fontsize=8)
axs[0].set_ylabel('Median standard uncertainty'); axs[0].legend(fontsize=6.5, loc='upper right'); fig.tight_layout(); fig.savefig(F + 'fig5_budget.png', dpi=300); plt.close(fig)
# ---------------- Fig 5: calibration slope and bias by strata (M4)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for (n, nm), col in zip(DS, COL):
    s = R[n]['strata']; axs[0].plot(range(len(s)), [r['bias'] for r in s], marker='o', color=col, label=nm); axs[1].plot(range(len(s)), [r['slope'] for r in s], marker='o', color=col)
axs[0].axhline(0, color='grey', lw=0.6); axs[1].axhline(1, color='grey', lw=0.6, ls=':')
for ax, yl in zip(axs, ['Mean bias $\\bar\\Phi-\\bar y$', 'Reliability slope']):
    ax.set_xticks(range(5)); ax.set_xticklabels(labs); ax.set_xlabel('Number of input quantities'); ax.set_ylabel(yl)
axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(F + 'fig3_strata.png', dpi=300); plt.close(fig)
print('ok')
