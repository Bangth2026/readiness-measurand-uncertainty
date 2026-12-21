import re
from docx import Document
from docx.shared import Pt, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import parse_xml
import pickle
OMML = pickle.load(open('/tmp/eq5/omml.pkl','rb'))

SRC = '/tmp/ms5/manuscript.md'
OUT = '/tmp/ms5/Manuscript_Measurement_R5.docx'
FIG = '/tmp/out5/fig/'


A9 = "ASSISTments 2009"; A17 = "ASSISTments 2017"; ALG = "Algebra 2005-2006"
TABLES = {
'TABLE1': ("Table 1. Notation.", ["Symbol", "Meaning"], [
 ["s, t", "Learner; target skill not yet encountered by s"],
 ["θ_s", "Latent mastery state of s at first exposure to t"],
 ["R(s,t)", "Measurand: P(correct first response on t | θ_s), Eq. (1)"],
 ["k_i, n_i", "Correct and total responses in the last n_i ≤ N = 5 original responses on practised skill c_i"],
 ["μ_i, u(μ_i)", "Jeffreys posterior mean and standard deviation of mastery on c_i, Eq. (2)"],
 ["w_i = w(c_i, t), u(w_i)", "Graph weight of edge c_i → t, Eq. (3), and its bootstrap standard uncertainty"],
 ["P_t(s)", "Practised skills of s with an edge into t"],
 ["Φ, Φ_L, Φ_max", "Indications: graph weighted mean (4), Rasch-type logistic (6), graph max aggregation"],
 ["g, Φ_c = g(Φ)", "Calibration function (isotonic, cross-fitted) and measured value, Eq. (7)"],
 ["c_μ,i, c_w,i", "Sensitivity coefficients of Eq. (4), Eq. (5)"],
 ["u_μ, u_W, u_g", "Uncertainty components from mastery inputs, function parameters, calibration function"],
 ["u_c", "Combined standard uncertainty of the reading, from u_μ, u_W, u_g"],
 ["u_D", "Definitional component, Var(R | Φ_c)^1/2 (lower bound, Eq. (10))"],
 ["u_R", "Uncertainty about the measurand given the reading, Eq. (8); u_R,low without u_μ"],
 ["U, U_R", "Expanded uncertainties 2u_c and 2u_R"],
 ["R̃_A^s, R̃_B^s", "Stacked DKT references trained on disjoint halves of the training learners"],
 ["s_r", "Standard deviation over independent learner partitions (intermediate precision)"]]),
'TABLE2': ("Table 2. Graph readings on ASSISTments 2009. Main partition (seed 42, 8,602 test events): AUC with learner-level 95% CI (B = 2,000), Brier score and paired ΔAUC with CI. Repeated partitions (seeds 100-119): mean (s_r) of the AUC and of ΔAUC, with the number of partitions in which Φ exceeded the reading.", ["Reading", "AUC, main [95% CI]", "Brier, main", "ΔAUC Φ minus reading, main [95% CI]", "AUC, 20 partitions", "ΔAUC, 20 partitions (Φ higher)"], [
 ["Crisp reading", "0.537 [0.525, 0.548]", "0.416", "0.102 [0.087, 0.117]", "0.533 (0.0054)", "0.092 (0.0061) (20/20)"],
 ["Max aggregation Φ_max", "0.542 [0.529, 0.557]", "0.245", "0.096 [0.079, 0.113]", "0.554 (0.0040)", "0.072 (0.0067) (20/20)"],
 ["Mastery-only (all practised skills)", "0.634 [0.617, 0.651]", "0.236", "0.0040 [0.0002, 0.0080]", "0.624 (0.0061)", "0.0011 (0.0023) (13/20)"],
 ["Uniform weights, same edges", "0.637 [0.620, 0.654]", "0.236", "0.0012 [0.0006, 0.0018]", "0.624 (0.0055)", "0.0013 (0.0003) (20/20)"],
 ["Weighted mean Φ, Eq. (4)", "0.638 [0.621, 0.655]", "0.236", "-", "0.625 (0.0055)", "-"],
 ["Base rate (constant)", "-", "0.242", "-", "-", "-"]]),
'TABLE3': ("Table 3. Ablation of the weight definition (main partition). rescale: Eq. (3); uniform: w = 1 on the same edges; pos: shrunk correlation, negative values removed; sig: raw correlation on edges with significantly positive r (one-sided 5%). ECE before and after cross-fitted calibration; Brier score of the calibrated value.", ["Dataset", "Weights", "Edges", "AUC", "ECE raw", "ECE calibrated", "Brier calibrated"], [
 [A9, "rescale", "4,011", "0.638", "0.088", "0.017", "0.226"], [A9, "uniform", "4,011", "0.637", "0.088", "0.015", "0.227"],
 [A9, "pos", "3,622", "0.641", "0.087", "0.018", "0.226"], [A9, "sig", "1,191", "0.621", "0.081", "0.013", "0.228"],
 [A17, "rescale", "4,931", "0.650", "0.056", "0.007", "0.219"], [A17, "uniform", "4,931", "0.648", "0.056", "0.010", "0.219"],
 [A17, "pos", "4,813", "0.659", "0.055", "0.012", "0.217"], [A17, "sig", "2,294", "0.659", "0.055", "0.015", "0.217"],
 [ALG, "rescale", "1,598", "0.547", "0.079", "0.011", "0.240"], [ALG, "uniform", "1,598", "0.547", "0.081", "0.011", "0.240"],
 [ALG, "pos", "1,306", "0.562", "0.072", "0.009", "0.238"], [ALG, "sig", "242", "0.587", "0.081", "0.015", "0.234"]]),
'TABLE4': ("Table 4. Calibration on ASSISTments 2009 test events: ECE (ten equal-frequency bins) with learner-level 95% CI (B = 500) and sampling floor, and the Brier score with its Murphy decomposition (uncertainty term 0.2419) and within-bin residual [57]. DKT on the 7,404 events with at least one input and one earlier response; other rows on 8,602 events. The keep-or-calibrate decision was made on training data (Section 3.5): out-of-fold ECE 0.082 → 0.011 (floor 0.008) for the graph, 0.0098 → 0.0055 (floor 0.0080) for the Rasch-type function.", ["Reading", "ECE [95% CI]", "ECE floor", "Brier", "Reliability", "Resolution", "Within-bin", "AUC"], [
 ["Graph Φ, raw", "0.088 [0.072, 0.104]", "0.012", "0.2359", "0.0092", "0.0157", "0.0005", "0.638"],
 ["Graph Φ_c, calibrated", "0.017 [0.012, 0.033]", "0.011", "0.2262", "0.0006", "0.0157", "-0.0006", "0.640"],
 ["Mastery-only, raw", "0.085", "0.012", "0.2359", "0.0089", "0.0146", "-0.0002", "0.634"],
 ["Φ_max, raw", "0.085", "0.013", "0.2454", "0.0088", "0.0036", "-0.0017", "0.542"],
 ["Rasch-type Φ_L, raw (retained)", "0.012", "-", "0.2023", "-", "-", "-", "0.733"],
 ["Rasch-type, calibrated (rejected)", "0.028", "-", "0.2036", "-", "-", "-", "0.732"],
 ["DKT ensemble, raw", "0.045", "-", "0.1940", "-", "-", "-", "0.765"],
 ["DKT ensemble, calibrated", "0.007", "-", "0.1902", "-", "-", "-", "0.761"]]),
'TABLE5': ("Table 5. Uncertainty components of the graph function on the 7,404 ASSISTments 2009 test events with at least one input (medians over events).", ["Component", "Evaluation", "Median", "Remarks"], [
 ["u_μ(Φ)", "LPU, Eq. (9) (exact)", "0.0602", "Φ linear in μ"],
 ["u_μ(Φ)", "MCM, M = 10^4", "0.0601", "|LPU − MCM|/MCM: median 0.49%, 95th pct 1.4%; MC rel. SE 0.70% (expected 0.71%)"],
 ["u_μ(Φ)", "MCM, M = 10^5 (1,000 events)", "-", "|LPU − MCM|/MCM: median 0.16%, max 0.86% (expected SE 0.22%)"],
 ["u_W(Φ)", "LPU, Eq. (9)", "0.0018", "diagonal, edge set fixed"],
 ["u_W(Φ)", "MCM, edge set fixed (M = 200)", "0.0018", "agrees with LPU"],
 ["u_W(Φ)", "MCM, edge set re-estimated (M = 200)", "0.0032", "99th pct 0.075, max 0.204; 0.0057 with structural change (55% of events), 0.0017 without"],
 ["Share of u_μ² in u_c²(Φ)", "MCM", "97%", "mean over events"],
 ["u_g(Φ_c)", "MCM, learner bootstrap of g", "0.0135", "10% of variance of Φ_c"],
 ["u_c(Φ_c)", "MCM, μ, W, g jointly (M = 200)", "0.053", "mean 0.062; 95% interval width 0.188"],
 ["u_c(Φ_c) by inputs 1-2 / 3-5 / 6-10 / 11-20 / >20", "MCM", "0.117 / 0.082 / 0.060 / 0.051 / 0.036", "n = 1,181 / 1,379 / 1,470 / 1,306 / 2,068"],
 ["u_D(Φ_c)", "Eq. (10), stacked covariance", "0.150", "lower bound; median within-bin calibration slope 1.13"],
 ["u_D(Φ_c), comparison", "variance of full DKT / covariance unstacked", "0.200 / 0.180", "inflated by reference noise and missing Φ_c information"],
 ["u_R, U_R", "Eq. (8)", "0.167, 0.33", "u_D² is 84% of u_R² (mean over events); without u_μ: 0.151, 0.30"],
 ["Events with U < 0.10; U_R < 0.20", "-", "45%; 0%", "U_R < 0.30: 8%"]]),
'TABLE6': ("Table 6. Worked budget for one ASSISTments 2009 test reading: target skill Multiplication Fractions, five inputs, first response incorrect. Φ = 0.474, Φ_c = 0.397; u_μ(Φ) = 0.080, u_W(Φ) = 0.007, u_g = 0.022, u_c(Φ_c) = 0.054 (MCM), U = 0.11; u_D = 0.112 for this bin, u_R = (u_D² + u_c²)^1/2 = 0.124 (0.115 without u_μ), U_R = 0.25. Diagnostic index c_μ,i (1 − μ_i).", ["Prerequisite c_i", "k/n", "μ_i", "u(μ_i)", "w_i", "u(w_i)", "c_μ,i", "c_μ,i u(μ_i)", "Diagnostic index"], [
 ["Venn Diagram", "0/4", "0.100", "0.122", "0.567", "0.037", "0.198", "0.024", "0.178"],
 ["Percent Of", "0/4", "0.100", "0.122", "0.592", "0.032", "0.206", "0.025", "0.186"],
 ["Add./Sub. Positive Decimals", "3/5", "0.583", "0.186", "0.532", "0.026", "0.185", "0.035", "0.077"],
 ["Add./Sub. Fractions", "2/2", "0.833", "0.186", "0.612", "0.020", "0.213", "0.040", "0.036"],
 ["Mult./Div. Integers", "1/1", "0.750", "0.250", "0.566", "0.021", "0.197", "0.049", "0.049"]]),
'TABLE7': ("Table 7. Repeatability of the graph procedure over independent learner partitions: mean (s_r). ASSISTments 2009: 20 partitions (seeds 100-119); others: 10 partitions (seeds 100-109). u_W and u_c(Φ_c) with M = 30 per partition.", ["Characteristic", A9, A17, ALG], [
 ["AUC of Φ", "0.625 (0.0055)", "0.648 (0.0089)", "0.552 (0.0104)"],
 ["ΔAUC, Φ minus mastery-only", "0.0011 (0.0023)", "0.0010 (0.0005)", "0.0028 (0.0046)"],
 ["ECE raw", "0.084 (0.0086)", "0.053 (0.0047)", "0.077 (0.0093)"],
 ["ECE calibrated", "0.017 (0.0046)", "0.013 (0.0037)", "0.027 (0.0079)"],
 ["Brier calibrated", "0.228 (0.0024)", "0.221 (0.0024)", "0.237 (0.0027)"],
 ["u_μ(Φ)", "0.060 (0.0018)", "0.055 (0.0005)", "0.038 (0.0022)"],
 ["u_W(Φ)", "0.0031 (0.0002)", "0.0027 (0.0001)", "0.0033 (0.0001)"],
 ["u_c(Φ_c)", "0.055 (0.0020)", "0.060 (0.0017)", "0.032 (0.0028)"],
 ["Share of u_μ² in u_c²(Φ)", "0.968 (0.0033)", "0.992 (0.0006)", "0.944 (0.0048)"],
 ["Range of AUC", "0.615-0.634", "0.631-0.662", "0.534-0.567"]]),
'TABLE8': ("Table 8. Three measurement functions and reference sequence models on the events every method can score (ASSISTments 2009: 7,404; ASSISTments 2017: 15,647; Algebra: 2,529). AUC with learner-level 95% CI (B = 1,000) for the main partition and mean (s_r) over repeated partitions (20, 10, 10) where refitting is cheap. u_c, u_D, U_R and the fraction of events with U_R < 0.20: medians or fractions over events (U_R is the median of per-event values; in brackets, the lower bound without u_μ). u_c is the median of the per-event quadrature sum, which need not equal the quadrature sum of the component medians. The Rasch-type function is reported raw, as the training-data decision prescribes. DKT is the reference for u_D and has none of its own.", ["Dataset", "Function", "AUC, main [95% CI]", "AUC, repeated", "Brier", "u_c", "u_D", "U_R [lower bound]", "U_R < 0.20"], [
 [A9, "Graph Φ_c", "0.644 [0.625, 0.663]", "0.625 (0.0055)", "0.222", "0.053", "0.150", "0.33 [0.30]", "0%"],
 [A9, "Rasch-type Φ_L", "0.742 [0.730, 0.755]", "0.730 (0.0052)", "0.198", "0.051", "0.065", "0.18 [0.14]", "71%"],
 [A9, "DKT ensemble", "0.765 [0.753, 0.777]", "-", "0.190 (cal.)", "0.062", "-", "-", "-"],
 [A9, "DKT, pyKT configuration", "0.766 [0.753, 0.778]", "-", "0.190", "-", "-", "-", "-"],
 [A9, "SAKT", "0.746 [0.733, 0.759]", "-", "0.200", "-", "-", "-", "-"],
 [A17, "Graph Φ_c", "0.649 [0.633, 0.665]", "0.648 (0.0089)", "0.220", "0.060", "0.127", "0.28 [0.25]", "1%"],
 [A17, "Rasch-type Φ_L", "0.714 [0.702, 0.725]", "0.710 (0.0042)", "0.205", "0.052", "0.044", "0.14 [0.10]", "83%"],
 [A17, "DKT ensemble", "0.727 [0.715, 0.738]", "-", "0.201 (cal.)", "0.051", "-", "-", "-"],
 [A17, "SAKT", "0.713 [0.700, 0.724]", "-", "0.204", "-", "-", "-", "-"],
 [ALG, "Graph Φ_c", "0.553 [0.527, 0.578]", "0.552 (0.0104)", "0.240", "0.028", "0.250", "0.50 [0.50]", "0%"],
 [ALG, "Rasch-type Φ_L", "0.816 [0.797, 0.832]", "0.815 (0.0081)", "0.169", "0.040", "0.054", "0.14 [0.13]", "90%"],
 [ALG, "DKT ensemble", "0.818 [0.800, 0.834]", "-", "0.170 (cal.)", "0.064", "-", "-", "-"],
 [ALG, "SAKT", "0.793 [0.775, 0.811]", "-", "0.190", "-", "-", "-", "-"]]),
'TABLE9': ("Table 9. Reproducibility of the graph procedure on three datasets (identical event rule, parameters and seeds; main partition). Uncertainties are medians over test events with at least one input.", ["Characteristic", A9, A17, ALG], [
 ["Learners, training / test", "2,952 / 1,265", "1,196 / 513", "402 / 172"],
 ["Test events (with ≥ 1 input)", "8,602 (7,404)", "16,196 (15,647)", "2,809 (2,529)"],
 ["Proportion correct", "0.590", "0.379", "0.590"],
 ["Edges (density)", "4,011 (0.27)", "4,931 (0.49)", "1,598 (0.13)"],
 ["AUC of Φ [95% CI]", "0.638 [0.621, 0.655]", "0.650 [0.634, 0.665]", "0.547 [0.520, 0.575]"],
 ["ΔAUC, Φ minus mastery-only [95% CI]", "0.0040 [0.0002, 0.0080]", "0.0006 [-0.0005, 0.0017]", "-0.0011 [-0.0103, 0.0081]"],
 ["Training decision: out-of-fold ECE raw → calibrated (floor)", "0.082 → 0.011 (0.008)", "0.055 → 0.005 (0.006)", "0.075 → 0.025 (0.015)"],
 ["Test: ECE raw → calibrated (floor)", "0.088 → 0.017 (0.011)", "0.056 → 0.007 (0.009)", "0.079 → 0.011 (0.014)"],
 ["Brier raw → calibrated (base rate)", "0.236 → 0.226 (0.242)", "0.223 → 0.219 (0.235)", "0.248 → 0.240 (0.242)"],
 ["Range of Φ_c", "0.16-0.71", "0.08-0.80", "0.55-0.78"],
 ["u_μ(Φ), LPU / MCM", "0.0602 / 0.0601", "0.0550 / 0.0550", "0.0367 / 0.0367"],
 ["Median |LPU − MCM|/MCM for u_μ", "0.49%", "0.48%", "0.49%"],
 ["u_W(Φ): LPU / MCM fixed / MCM full", "0.0018 / 0.0018 / 0.0032", "0.0022 / 0.0022 / 0.0027", "0.0024 / 0.0026 / 0.0034"],
 ["Events affected by structural change", "55%", "39%", "56%"],
 ["Share of u_μ² in u_c²(Φ)", "97%", "99%", "94%"],
 ["u_g, u_c(Φ_c)", "0.014, 0.053", "0.010, 0.060", "0.014, 0.028"],
 ["Events with U < 0.10 (u_c only)", "45%", "33%", "74%"],
 ["u_D(Φ_c), Eq. (10) (variance estimator)", "0.150 (0.200)", "0.127 (0.160)", "0.250 (0.280)"],
 ["Median within-bin calibration slope of stacked reference", "1.13", "1.07", "0.99"],
 ["u_R, U_R (share of u_D² in u_R²)", "0.167, 0.33 (84%)", "0.141, 0.28 (74%)", "0.251, 0.50 (97%)"],
 ["u_R without u_μ (lower bound)", "0.151", "0.127", "0.251"],
 ["Next response: mean prediction / observed", "0.572 / 0.664", "0.415 / 0.448", "0.660 / 0.700"],
 ["Coverage of 95% beta-binomial interval, next five", "97.9%", "97.6%", "98.3%"]]),
'TABLE10': ("Table 10. Sensitivity of the graph function to its parameters on ASSISTments 2009 (one parameter varied at a time; baseline N = 5, K = 50, τ = 30; main partition).", ["Setting", "Edges", "AUC of Φ", "ECE raw", "u_μ(Φ)"], [
 ["N = 3", "4,011", "0.619", "0.111", "0.063"], ["N = 5 (baseline)", "4,011", "0.638", "0.088", "0.060"], ["N = 10", "4,011", "0.647", "0.075", "0.058"],
 ["K = 0", "4,011", "0.639", "0.088", "0.060"], ["K = 10", "4,011", "0.639", "0.088", "0.060"], ["K = 200", "4,011", "0.638", "0.088", "0.060"],
 ["τ = 10", "5,909", "0.635", "0.086", "0.058"], ["τ = 100", "865", "0.609", "0.089", "0.074"]]),
}
FIGS = {
'FIG1': ('fig1_model.png', 6.3, "Fig. 1. Estimator-independent measurement model. Mastery inputs (component u_μ) and the parameters of the measurement function f (u_W) give the indication Φ; the calibration function g (u_g) gives the measured value Φ_c, whose combined uncertainty u_c describes the dispersion of the reading. The definitional component u_D, the dispersion of R(s,t) among learners with the same Φ_c, enters, together with u_c, the uncertainty about the measurand given the reading, U_R. Reference information for calibration consists of outcome frequencies (dashed arrow)."),
'FIG2': ('fig2_reliability.png', 3.3, "Fig. 2. Calibration diagram of the graph function on the ASSISTments 2009 test events (ten equal-frequency bins; bins merge where the calibrated value is tied). The raw curve is not monotone: it falls between the 7th and 8th bins and again in the top bin. The shaded band marks the range of the calibrated value (0.16-0.71)."),
'FIG4': ('fig4_uncertainty.png', 3.6, "Fig. 4. Median combined standard uncertainty u_c(Φ_c) (Monte Carlo, μ, W and g varied jointly) by number of input quantities on the three datasets. The dotted line corresponds to U = 2u_c = 0.10."),
'FIG5': ('fig5_budget.png', 6.3, "Fig. 5. Median combined uncertainty of the reading u_c (inputs, parameters, calibration) and lower bound of the definitional component u_D (Eq. (10)) for the three measurement functions on the three datasets. DKT serves as the reference for u_D and has no bound of its own."),
'FIG3': ('fig3_strata.png', 6.0, "Fig. 3. Calibration of the raw graph indication by number of input quantities: mean bias (left) and slope of the regression of outcome on Φ (right). A positive bias in every stratum indicates a level shift; a slope below one at few inputs indicates regression dilution."),
}
ALGS = """Algorithm 1. Estimation of graph weights (training learners only)
Input: training events (s, t, y, {(c_i, k_i, n_i)}); minimum support τ = 30; shrinkage K = 50
1: for each pair (c_i, c_j) with n_ij ≥ τ: r_ij ← Pearson(μ_i, y) over events on c_j; w_raw ← (r_ij + 1)/2
2: w̄ ← support-weighted mean of w_raw
3: w(c_i, c_j) ← (n_ij w_raw + K w̄)/(n_ij + K)
Output: weight map W (edge set and weights)

Algorithm 2. Measured value and LPU for one event (s, t)
Input: W, u(w), practised inputs (k_i, n_i), calibration function g
1: P ← {c_i practised by s with (c_i, t) in W}; if P = ∅ return base rate
2: μ_i, u(μ_i) from Eq. (2); Φ ← Σ w_i μ_i / Σ w_i
3: c_μ,i ← w_i/Σw; c_w,i ← (μ_i − Φ)/Σw; u_μ ← (Σ c_μ,i² u²(μ_i))^1/2; u_W ← (Σ c_w,i² u²(w_i))^1/2
4: Φ_c ← g(Φ) if, on training data, calibration reduces the out-of-fold ECE by more than its floor; else Φ_c ← Φ
Output: Φ_c, u_μ, u_W, diagnostic indices c_μ,i (1 − μ_i)

Algorithm 3. Learner-level (cluster) bootstrap for AUC, ECE and paired differences
1: for b = 1..B: draw test learners with replacement; take all events of each drawn learner
2:   compute AUC (or ECE) of each reading and paired differences on the same resample
3: report 2.5th and 97.5th percentiles and the proportion of differences ≤ 0 (one-sided p-value)

Algorithm 4. Monte Carlo evaluation (JCGM 101)
1: mastery: for m = 1..10^4 (blocks of 500): μ_i,m ~ Beta(k_i + 1/2, n_i − k_i + 1/2); Φ_m with W fixed; u_μ ← SD
2: parameters: for m = 1..200: resample training learners; re-estimate W_m (Algorithm 1), edge set included; Φ with μ fixed;
   repeat with the edge set of W held fixed; u_W ← SD
3: measured value: for m = 1..200: W_m, μ_m and g_m (g re-fitted on learner-resampled calibration pairs); Φ_c,m ← g_m(Φ(W_m, μ_m))
4: u_c(Φ_c) ← SD over m; 95% coverage interval ← 2.5th and 97.5th percentiles

Algorithm 5. Lower bound of the definitional component (Eq. (10))
1: split training learners into disjoint halves; train DKT references A and B (2 networks each) on each half
2: calibrate and stack each reference with Φ_c: logistic regression of y on logit R̃, logit Φ_c and their product, cross-fitted over test learners
3: split events into ten equal-frequency bins of Φ_c
4: for each bin b: u_D²(b) ← max(Cov(R̃_A^s, R̃_B^s in b), 0); check: slope of y on (R̃_A^s + R̃_B^s)/2 in b
5: u_R ← (u_D² + u_c²)^1/2, lower bound (u_D² + u_W² + u_g²)^1/2; U_R ← 2 u_R"""

doc = Document()
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
st.paragraph_format.line_spacing = 2.0
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.5)
# line numbers
sectPr = doc.sections[0]._sectPr
ln = sectPr.makeelement(qn('w:lnNumType'), {qn('w:countBy'): '1', qn('w:restart'): 'continuous'}); sectPr.append(ln)

def add_inline(p, text):
    parts = re.split(r'(\*\*.+?\*\*)', text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            p.add_run(part[2:-2]).bold = True
        elif part:
            p.add_run(part)

def table(key):
    cap, head, rows = TABLES[key]
    p = doc.add_paragraph(); r = p.add_run(cap); r.font.size = Pt(10)
    tb = doc.add_table(rows=1, cols=len(head)); tb.style = 'Table Grid'
    for i, h in enumerate(head):
        c = tb.rows[0].cells[i]; c.text = ''; rr = c.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(9)
    for row in rows:
        cells = tb.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''; rr = cells[i].paragraphs[0].add_run(v); rr.font.size = Pt(9)
    for row in tb.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.line_spacing = 1.0
    doc.add_paragraph()

def figure(key):
    f, w, cap = FIGS[key]
    doc.add_picture(FIG + f, width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(); r = p.add_run(cap); r.font.size = Pt(10)

lines = open(SRC).read().splitlines()
fig1_done = False
for ln_ in lines:
    s = ln_.rstrip()
    if not s: continue
    if s.startswith('% TITLE:'):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(s[8:].strip()); r.bold = True; r.font.size = Pt(14)
        continue
    if s.startswith('## '):
        doc.add_heading(s[3:], level=2); continue
    if s.startswith('# '):
        doc.add_heading(s[2:], level=1); continue
    m = re.fullmatch(r'\[(TABLE\d+|FIG\d|ALGS)\]', s)
    if m:
        k = m.group(1)
        if k.startswith('TABLE'): table(k)
        elif k.startswith('FIG'): figure(k)
        else:
            for a in ALGS.split('\n'):
                p = doc.add_paragraph(); r = p.add_run(a); r.font.name = 'Courier New'; r.font.size = Pt(9)
                p.paragraph_format.line_spacing = 1.0
                if a.startswith('Algorithm'): r.bold = True
        continue
    if s.startswith('[EQ]'):
        num = re.search(r'\((\d+)\)\s*$', s).group(1)
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        xml = OMML[num].replace('<m:oMathPara>', '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">', 1)
        p._p.append(parse_xml(xml)); continue
    if s.startswith('- '):
        p = doc.add_paragraph(style='List Bullet'); add_inline(p, s[2:]); continue
    p = doc.add_paragraph(); add_inline(p, s)
doc.save(OUT); print('saved', OUT)
