"""
Distraction-Induced Lane Departures in Drivers with Traumatic Brain Injury
Full analysis script: reproduces every number, table and figure in the paper.

Dataset: TBItasks6.csv (Neyens, Boyle & Schultheis; NIH R01-HD050718).
The dataset is not distributed with this code (data sharing agreement);
see the paper's Data Availability statement.

Analytic sample: N = 35 (16 TBI + 19 HC), matching Neyens et al. (2015).
  TBI005 excluded: latDepart missing for every task and baseline segment.
  TBI024 excluded: data for the Radio task only (1 of 3 tasks).

Usage:  python tbi_lane_departure_analysis.py [path/to/TBItasks6.csv]
Figures are written to ./figures/ (EPS + PNG).
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "TBItasks6.csv"
FIG_DIR = "figures"
EXCLUDE = ["TBI005", "TBI024"]
TASKS = ["CD", "Radio", "Coin"]
BASE = {"CD": "Cdbase", "Radio": "Radiobase", "Coin": "Coinbase"}
TASK_LABEL = {"CD": "CD Selection", "Radio": "Radio Tuning", "Coin": "Coin Sorting"}
HZ = 5  # data acquisition rate; Frames / HZ = segment duration in seconds
B = 10_000
SEED = 42


def header(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def cohens_d(a, b):
    """Cohen (1988) pooled-SD d."""
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    b = np.asarray(b, float); b = b[~np.isnan(b)]
    n1, n2 = len(a), len(b)
    pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0


def boot_d(a, b):
    """Percentile bootstrap CI for d (legacy global NumPy RNG, seeded per table)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ds = [cohens_d(np.random.choice(a, len(a), replace=True),
                   np.random.choice(b, len(b), replace=True)) for _ in range(B)]
    return np.percentile(ds, [2.5, 97.5])


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, p[i] * (len(p) - rank)))
        adj[i] = running
    return adj


def partial_spearman(x, y, z):
    """Partial Spearman via rank transformation (Conover & Iman, 1981)."""
    rxy = stats.spearmanr(x, y)[0]
    rxz = stats.spearmanr(x, z)[0]
    ryz = stats.spearmanr(y, z)[0]
    pr = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    n = len(x)
    t = pr * np.sqrt((n - 3) / (1 - pr ** 2))
    return pr, 2 * stats.t.sf(abs(t), df=n - 3), n


# ── Load ──────────────────────────────────────────────────────────────────────
raw = pd.read_csv(DATA_PATH)
df = raw[~raw["Part"].isin(EXCLUDE)].copy()
df["dur"] = df["Frames"] / HZ
task_df = df[df["Tasktype"].isin(TASKS)].copy()
base_df = df[df["Tasktype"].isin(BASE.values())].copy()


def sel(group=None, task=None, frame=task_df):
    m = pd.Series(True, index=frame.index)
    if group is not None:
        m &= frame["Status"] == group
    if task is not None:
        m &= frame["Tasktype"] == task
    return frame[m]


header("0. SAMPLE AND PARTICIPANTS")
for p in EXCLUDE:
    r = raw[raw["Part"] == p]
    print(f"  Excluded {p}: segments={sorted(r['Tasktype'])}, "
          f"latDepart non-missing={r['latDepart'].notna().sum()}, "
          f"Taskcorrect={r['Taskcorrect'].dropna().tolist()}")
people = df.drop_duplicates("Part")
for g in ["TBI", "HC"]:
    s = people[people["Status"] == g]
    print(f"  {g}: n={len(s)}, age M={s['Age'].mean():.1f} SD={s['Age'].std():.1f}, "
          f"sex={s['Sex'].value_counts().to_dict()}")
t = stats.ttest_ind(people.loc[people.Status == "TBI", "Age"], people.loc[people.Status == "HC", "Age"])
print(f"  Age t({int(t.df)}) = {t.statistic:.2f}, p = {t.pvalue:.3f}")
y = task_df["latDepart"].dropna()
print(f"  Task observations with latDepart: n={len(y)}; zeros={100*(y == 0).mean():.1f}%; "
      f"M={y.mean():.2f}; Var={y.var():.2f}")
yc = task_df[["latDepart", "CognitiveScore"]].dropna()["latDepart"]
print(f"  ...with CognitiveScore as well: n={len(yc)}; zeros={100*(yc == 0).mean():.1f}%; "
      f"M={yc.mean():.2f}; Var={yc.var():.2f}")
print(f"  Task observations with gaze data: {task_df['NumberofGlances'].notna().sum()} of {len(y)}")

# ── 1. Descriptives + Cohen's d (Table 1) ────────────────────────────────────
header("1. TABLE 1: lane departures by group and task (bootstrap B=10,000, seed=42)")
np.random.seed(SEED)
desc = {}
for task in TASKS:
    a = sel("TBI", task)["latDepart"].dropna().values
    b = sel("HC", task)["latDepart"].dropna().values
    d = cohens_d(a, b); lo, hi = boot_d(a, b)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    rb = 2 * u.statistic / (len(a) * len(b)) - 1  # positive = TBI > HC
    desc[task] = (a, b, d)
    print(f"  {task:<5} TBI M={a.mean():.3f} SD={a.std(ddof=1):.3f} n={len(a)} any={100*(a > 0).mean():.0f}% | "
          f"HC M={b.mean():.3f} SD={b.std(ddof=1):.3f} n={len(b)} any={100*(b > 0).mean():.0f}% | "
          f"d={d:.2f} [{lo:.2f}, {hi:.2f}] | MWU U={u.statistic:.1f} p={u.pvalue:.3f} r_rb={rb:.3f}")

# ── 2. Rate-normalised departures (Table 2) ──────────────────────────────────
header("2. TABLE 2: departures per minute, segment durations")
np.random.seed(SEED)
for task in TASKS:
    s = sel(task=task).assign(rate=lambda x: x["latDepart"] / x["dur"] * 60)
    a = s.loc[s.Status == "TBI", "rate"].dropna().values
    b = s.loc[s.Status == "HC", "rate"].dropna().values
    d = cohens_d(a, b); lo, hi = boot_d(a, b)
    da = s.loc[s.Status == "TBI", "dur"]; dh = s.loc[s.Status == "HC", "dur"]
    pdur = stats.mannwhitneyu(da, dh, alternative="two-sided").pvalue
    bs = sel(task=BASE[task], frame=base_df)
    print(f"  {task:<5} rate TBI {a.mean():.2f} ({a.std(ddof=1):.2f}) HC {b.mean():.2f} ({b.std(ddof=1):.2f}) "
          f"d={d:.2f} [{lo:.2f}, {hi:.2f}] | task dur TBI {da.mean():.1f}s HC {dh.mean():.1f}s p={pdur:.3f} | "
          f"base dur TBI {bs.loc[bs.Status == 'TBI', 'dur'].mean():.1f}s HC {bs.loc[bs.Status == 'HC', 'dur'].mean():.1f}s")

# ── 3. Wilcoxon task vs baseline + Holm (Table 3) ────────────────────────────
header("3. TABLE 3: Wilcoxon signed-rank, task vs matched baseline (Holm across 6)")
rows = []
for g in ["TBI", "HC"]:
    for task in TASKS:
        tk = sel(g, task).set_index("Part")["latDepart"]
        bs = sel(g, BASE[task], frame=base_df).set_index("Part")["latDepart"]
        m = pd.concat([tk.rename("t"), bs.rename("b")], axis=1).dropna()
        diff = m["t"] - m["b"]
        w = stats.wilcoxon(diff)  # zero differences dropped (Wilcoxon method)
        rows.append((g, task, diff.mean(), w.statistic, w.pvalue, len(diff), int((diff != 0).sum())))
adj = holm([r[4] for r in rows])
for r, a in zip(rows, adj):
    print(f"  {r[0]:<3} {r[1]:<5} MΔ={r[2]:+.3f} W={r[3]:.1f} p={r[4]:.3f} Holm p={a:.3f} "
          f"n={r[5]} (non-zero differences={r[6]})")

# ── 4. CognitiveScore × lane departures ──────────────────────────────────────
header("4. COGNITIVESCORE × LANE DEPARTURES")
cog = task_df[["Part", "Status", "Tasktype", "CognitiveScore", "latDepart"]].dropna().copy()
r = stats.spearmanr(cog["CognitiveScore"], cog["latDepart"])
print(f"  Pooled Spearman r={r.statistic:.3f}, p={r.pvalue:.3f}, n={len(cog)} obs, {cog.Part.nunique()} participants")
for task in TASKS:
    s = cog[cog.Tasktype == task]
    r = stats.spearmanr(s["CognitiveScore"], s["latDepart"])
    print(f"    {task:<5} r={r.statistic:.3f}, p={r.pvalue:.3f}, n={len(s)}")
for g in ["TBI", "HC"]:
    s = cog[cog.Status == g]
    r = stats.spearmanr(s["CognitiveScore"], s["latDepart"])
    print(f"  Within {g}: r={r.statistic:.3f}, p={r.pvalue:.3f}, n={len(s)} obs, {s.Part.nunique()} participants")
pr, pp, pn = partial_spearman(cog["CognitiveScore"], cog["latDepart"], (cog["Status"] == "TBI").astype(int))
print(f"  Partial Spearman | group: r={pr:.3f}, p={pp:.3f}, n={pn}")

# Negative binomial GEE, clustered by participant, independence working correlation.
import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import NegativeBinomial, Poisson
from statsmodels.genmod.cov_struct import Independence

cog = cog.sort_values("Part").reset_index(drop=True)
X = sm.add_constant(cog["CognitiveScore"])
alpha = sm.NegativeBinomial(cog["latDepart"], X).fit(disp=0).params["alpha"]
print(f"  NB dispersion alpha (ML, NB2 regression): {alpha:.3f}")
for label, fam in [("NB-GEE, estimated alpha (primary)", NegativeBinomial(alpha=alpha)),
                   ("NB-GEE, alpha fixed at 1.0 (sensitivity)", NegativeBinomial(alpha=1.0)),
                   ("Poisson GEE (sensitivity)", Poisson())]:
    res = GEE(cog["latDepart"], X, groups=cog["Part"], family=fam, cov_struct=Independence()).fit()
    b, p = res.params["CognitiveScore"], res.pvalues["CognitiveScore"]
    lo, hi = res.conf_int().loc["CognitiveScore"]
    print(f"  {label}: β={b:.4f}, IRR={np.exp(b):.3f}, 95% CI [{lo:.4f}, {hi:.4f}], p={p:.3f}")

# ── 5. Quartiles (Table 4) ───────────────────────────────────────────────────
header("5. TABLE 4: CognitiveScore quartiles")
q1, q2, q3 = cog["CognitiveScore"].quantile([0.25, 0.50, 0.75])
cog["Q"] = pd.cut(cog["CognitiveScore"], [-np.inf, q1, q2, q3, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
print(f"  Boundaries: Q1<= {q1:.1f}, Q2<= {q2:.1f}, Q3<= {q3:.1f}")
quart = cog.groupby("Q", observed=True)["latDepart"].agg(["mean", "std", "count", "sem"])
for q, row in quart.iterrows():
    print(f"  {q}: M={row['mean']:.3f}, SD={row['std']:.3f}, n={int(row['count'])}")

# ── 6. Gaze (Section 3.4, Figure 4) ──────────────────────────────────────────
header("6. GAZE AND SPEED × LANE DEPARTURES")
hm_vars = ["latDepart", "CognitiveScore", "NumberofGlances", "SDSpeed", "Meanspeed"]
hm = task_df[["Part", "PercentEyesonTask"] + hm_vars].dropna()
print(f"  Complete cases on all Figure 4 variables: n={len(hm)} obs, {hm.Part.nunique()} participants")
for v in ["NumberofGlances", "PercentEyesonTask", "SDSpeed", "Meanspeed", "CognitiveScore"]:
    r = stats.spearmanr(hm["latDepart"], hm[v])
    print(f"  latDepart × {v}: r={r.statistic:.3f}, p={r.pvalue:.3f}")
for v in ["SDSpeed", "Meanspeed"]:
    r = stats.spearmanr(hm["CognitiveScore"], hm[v])
    print(f"  CognitiveScore × {v}: r={r.statistic:.3f}, p={r.pvalue:.3f}")
gz = task_df[["latDepart", "NumberofGlances", "PercentEyesonTask"]].dropna()
print(f"  Sensitivity, all observations with gaze data (n={len(gz)}):")
for v in ["NumberofGlances", "PercentEyesonTask"]:
    r = stats.spearmanr(gz["latDepart"], gz[v])
    print(f"    latDepart × {v}: r={r.statistic:.3f}, p={r.pvalue:.3f}")

# ── Figures ──────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs(FIG_DIR, exist_ok=True)
C_TBI, C_HC = "#E07B39", "#4878CF"


def save(fig, name):
    for ext in ("eps", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


# Figure 1
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(TASKS)); w = 0.32
for off, g, col, hatch, idx in [(-w / 2, "TBI", C_TBI, "///", 0), (w / 2, "HC", C_HC, "...", 1)]:
    means = [desc[t][idx].mean() for t in TASKS]
    sems = [stats.sem(desc[t][idx]) for t in TASKS]
    ax.bar(x + off, means, w, yerr=sems, capsize=5, color=col, hatch=hatch,
           edgecolor="white", label=g)
for i, t in enumerate(TASKS):
    ax.text(i, 2.45, f"d = {desc[t][2]:.2f}", ha="center", fontsize=9, color="#555")
ax.set_xticks(x, [TASK_LABEL[t] for t in TASKS]); ax.set_ylim(0, 2.8)
ax.set_ylabel("Mean Lane Departures (± SEM)")
ax.set_title("Lane Departure Frequency by Group and Task Condition", fontweight="bold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "Figure1_LaneDepartures")

# Figure 2
fig, ax = plt.subplots(figsize=(8, 5.5))
jit2 = np.random.default_rng(SEED)
for g, col, mk in [("TBI", C_TBI, "o"), ("HC", C_HC, "s")]:
    s = cog[cog.Status == g]
    yj = s["latDepart"] + jit2.uniform(-0.15, 0.15, len(s))  # vertical jitter for overplotting only
    ax.scatter(s["CognitiveScore"], yj, c=col, marker=mk, s=36, edgecolors="white", linewidths=0.6,
               label=g, zorder=3)
slope, icpt = np.polyfit(cog["CognitiveScore"], cog["latDepart"], 1)
xs = np.linspace(cog["CognitiveScore"].min(), cog["CognitiveScore"].max(), 50)
ax.plot(xs, icpt + slope * xs, "--", color="#555", lw=1.2, label="Linear trend\n(descriptive only)")
rp = stats.spearmanr(cog["CognitiveScore"], cog["latDepart"])
ax.text(0.98, 0.97, f"Spearman r = {rp.statistic:.3f}, p = {rp.pvalue:.3f}\nn = {len(cog)} observations",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
ax.set_ylim(-0.4, cog["latDepart"].max() + 0.6)
ax.set_xlabel("CognitiveScore (cognitive composite)"); ax.set_ylabel("Lane Departure Frequency")
ax.set_title("CognitiveScore and Lane Departures Across Task Conditions", fontweight="bold")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), framealpha=1); ax.spines[["top", "right"]].set_visible(False)
save(fig, "Figure2_CogScore_LaneDep")

# Figure 3: mean ± SEM by CognitiveScore quartile (distribution summarised in Table 4)
fig, ax = plt.subplots(figsize=(7, 5))
shades = ["#2F5F8A", "#4F7FAA", "#7FA3C8", "#B0C8E0"]
for i, (q, row) in enumerate(quart.iterrows()):
    ax.bar(i, row["mean"], 0.65, yerr=row["sem"], capsize=5, color=shades[i],
           edgecolor="#1F3F5F", linewidth=0.6, error_kw=dict(lw=1.2), zorder=2)
    ax.text(i, row["mean"] + row["sem"] + 0.04, f"{row['mean']:.2f}", ha="center", va="bottom", fontsize=10)
    ax.text(i, 0.04, f"n = {int(row['count'])}", ha="center", va="bottom", fontsize=9,
            color="white" if i < 2 else "#1F3F5F")
ax.set_xticks(range(4), ["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"])
ax.set_ylim(0, 1.8)
ax.set_xlabel("CognitiveScore quartile")
ax.set_ylabel("Lane departures per task (mean ± SEM)")
rq = stats.spearmanr(cog["CognitiveScore"], cog["latDepart"])
ax.text(0.98, 0.97, f"Spearman r = {rq.statistic:.3f}, p = {rq.pvalue:.3f}".replace("0.", ".").replace("-", "\u2212")
        + f"\n{len(cog)} observations, {cog.Part.nunique()} participants", transform=ax.transAxes,
        ha="right", va="top", fontsize=9.5, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#999999"))
ax.set_title("Lane Departure Frequency by Cognitive Quartile", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.grid(True, color="#DDDDDD", lw=0.8); ax.set_axisbelow(True)
save(fig, "Figure3_Quartile")

# Figure 4
labels = ["Lane\nDepartures", "Cognitive\nScore", "Glance\nFrequency", "Speed\nVariability", "Mean\nSpeed"]
corr = hm[hm_vars].corr(method="spearman").values
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(corr, cmap="PuOr", vmin=-1, vmax=1, interpolation="none")
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(corr[i, j]) > 0.6 else "black")
ax.set_xticks(range(5), labels, fontsize=9); ax.set_yticks(range(5), labels, fontsize=9)
fig.colorbar(im, ax=ax, label="Spearman r")
ax.set_title(f"Spearman Correlations Among Driving and Cognitive Variables\n"
             f"(n = {len(hm)} observations from {hm.Part.nunique()} participants; unadjusted for clustering)",
             fontweight="bold", fontsize=10)
save(fig, "Figure4_Heatmap")

# Graphical abstract (Elsevier: >= 1328 x 531 px, w x h). All numbers come from the analyses above.
def paired_cd(g):
    tk = sel(g, "CD").set_index("Part")["latDepart"]
    bs = sel(g, BASE["CD"], frame=base_df).set_index("Part")["latDepart"]
    m = pd.concat([tk.rename("t"), bs.rename("b")], axis=1).dropna()
    return m
cd_p = {r[0]: (r[4], a) for r, a in zip(rows, adj) if r[1] == "CD"}
rho = stats.spearmanr(cog["CognitiveScore"], cog["latDepart"])

fig = plt.figure(figsize=(13, 5.6))
gs = fig.add_gridspec(1, 2, wspace=0.28, left=0.06, right=0.97, top=0.80, bottom=0.21)
axL, axR = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

xs, k = [0, 1, 2.4, 3.4], 0
tops = {}
for g, col in [("TBI", C_TBI), ("HC", C_HC)]:
    m = paired_cd(g)
    for cond, hatch in [("b", ""), ("t", "//")]:
        v = m[cond]
        axL.bar(xs[k], v.mean(), 0.75, yerr=v.sem(), capsize=4, color=col if cond == "t" else "white",
                edgecolor=col, linewidth=1.6, hatch=hatch if cond == "t" else "", zorder=2)
        k += 1
    tops[g] = (m["t"].mean() + m["t"].sem(), m["b"].mean() + m["b"].sem(), len(m))
def bracket(ax, x0, x1, y, text, col):
    ax.plot([x0, x0, x1, x1], [y - 0.04, y, y, y - 0.04], color=col, lw=1.2)
    ax.text((x0 + x1) / 2, y + 0.04, text, ha="center", va="bottom", fontsize=10, color=col)
yT = max(tops["TBI"][:2]) + 0.12
yH = max(tops["HC"][:2]) + 0.12
bracket(axL, xs[0], xs[1], yT, f"p = {cd_p['TBI'][0]:.3f}".replace("0.", ".") +
        f"\n(Holm-adjusted p = {cd_p['TBI'][1]:.3f})".replace("0.", "."), "#8A3B12")
bracket(axL, xs[2], xs[3], yH, f"p = {cd_p['HC'][0]:.3f}, n.s.".replace("0.", "."), "#2A4F8F")
axL.set_xticks(xs, ["Baseline", "CD task", "Baseline", "CD task"])
axL.text(0.5, -0.15, f"TBI (n = {tops['TBI'][2]})", ha="center", transform=axL.get_xaxis_transform(), fontsize=10, color="#8A3B12", fontweight="bold")
axL.text(2.9, -0.15, f"HC (n = {tops['HC'][2]})", ha="center", transform=axL.get_xaxis_transform(), fontsize=10, color="#2A4F8F", fontweight="bold")
axL.set_ylim(0, max(yT, yH) + 0.45)
axL.set_ylabel("Lane departures (mean ± SEM)")
axL.set_title("TBI drivers: more lane departures during CD selection\n(within-driver, exploratory)", fontsize=11, fontweight="bold")

shades = ["#2F5F8A", "#4F7FAA", "#7FA3C8", "#B0C8E0"]
for i, (q, row) in enumerate(quart.iterrows()):
    axR.bar(i, row["mean"], 0.7, yerr=row["sem"], capsize=4, color=shades[i], edgecolor="#1F3F5F", linewidth=0.6, zorder=2)
    axR.text(i, row["mean"] + row["sem"] + 0.05, f"{row['mean']:.2f}", ha="center", fontsize=9.5)
axR.set_xticks(range(4), ["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"])
axR.set_xlabel("CognitiveScore quartile (driving-related cognitive screen)")
axR.set_ylabel("Lane departures (mean ± SEM)")
axR.set_ylim(0, 2.0)
axR.text(0.97, 0.95, f"Spearman r = {rho.statistic:.3f}, p = {rho.pvalue:.3f}".replace("0.", ".").replace("-", "\u2212") +
         f"\n{len(cog)} observations, {cog.Part.nunique()} drivers", transform=axR.transAxes,
         ha="right", va="top", fontsize=10, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#999999"))
axR.set_title("Lower cognitive scores, more lane departures\n(all tasks combined)", fontsize=11, fontweight="bold")
for ax in (axL, axR):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#DDDDDD", lw=0.8, zorder=0); ax.set_axisbelow(True)

fig.suptitle("Distraction-Induced Lane Departures in Drivers with TBI: Cognitive Predictors and ADAS Implications",
             fontsize=13, fontweight="bold", y=0.97)
fig.text(0.5, 0.025, f"Secondary analysis of on-road instrumented vehicle data  ·  N = {task_df.Part.nunique()} "
         f"(TBI = {task_df.loc[task_df.Status == 'TBI', 'Part'].nunique()}, HC = {task_df.loc[task_df.Status == 'HC', 'Part'].nunique()})"
         "  ·  Implications for lane keeping assist and driver monitoring systems",
         ha="center", fontsize=9.5, color="#444444")
for ext in ("eps", "pdf", "png"):
    fig.savefig(os.path.join(FIG_DIR, f"GraphicalAbstract.{ext}"), dpi=300)
plt.close(fig)

print(f"\nFigures written to ./{FIG_DIR}/")
print("Versions: numpy", np.__version__, "| pandas", pd.__version__, "| scipy",
      __import__("scipy").__version__, "| statsmodels", sm.__version__, "| matplotlib", matplotlib.__version__)
