import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data import prepare_data
from rag import Retriever, Generator, RAG
from judges import LLMJudge, NLIJudge, Router
from cache_utils import load_cache
from metrics import f1_score

# =====================================================
# STYLE (IEEE CLEAN / PUBLICATION READY)
# =====================================================
plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300
})

COLORS = {
    "proposed": "#4C72B0",
    "llm": "#55A868",
    "slm": "#DD8452",
    "neutral": "#999999",
    "dark": "#222222"
}

print("\n📊 Generating FINAL publication figures + tables...\n")

# =====================================================
# LOAD RESULTS
# =====================================================
with open("full_results.json", "r") as f:
    results = json.load(f)

df = pd.DataFrame(results)
df["method"] = df["method"].str.lower()

for c in ["accuracy", "cost", "gap", "lambda",
          "recall", "precision", "fpr",
          "latency", "token_cost"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

if "token_cost" not in df.columns:
    df["token_cost"] = df["cost"]

if "latency" not in df.columns:
    df["latency"] = 0.0

main_df = df[df["method"] == "best_config"].copy().sort_values("lambda")
best_df = df[df["method"] == "best_final"].copy()

baseline_names = ["slm", "llm", "random", "uncertainty", "threshold"]
baseline_df = df[df["method"].isin(baseline_names)].drop_duplicates("method")

ablation_df = df[df["method"].isin(
    ["best_config", "no_uncertainty", "slm_only"]
)].copy()

best = best_df.iloc[0] if len(best_df) > 0 else None


# =====================================================
# HELPERS
# =====================================================
def savefig(name):
    plt.tight_layout()
    plt.savefig(name + ".png", bbox_inches="tight")
    plt.savefig(name + ".pdf", bbox_inches="tight")
    plt.close()


# =====================================================
# 1. PARETO FRONTIER
# =====================================================
if len(main_df) > 0:

    x = main_df["token_cost"].fillna(main_df["cost"]).values
    y = main_df["accuracy"].values
    lambdas = main_df["lambda"].values

    plt.figure(figsize=(7, 5))
    plt.plot(x, y, marker="o", linewidth=2,
             color=COLORS["proposed"], label="Proposed Frontier")

    for xi, yi, lam in zip(x, y, lambdas):
        plt.text(xi, yi + 0.002, f"{lam:.2f}", fontsize=8, ha="center")

    if best is not None:
        bx = best["token_cost"] if pd.notna(best["token_cost"]) else best["cost"]
        by = best["accuracy"]

        plt.scatter(bx, by, s=180, color=COLORS["dark"])
        plt.annotate(
            f"Best λ={best['lambda']:.2f}",
            (bx, by),
            xytext=(bx + 0.03, by),
            arrowprops=dict(arrowstyle="->")
        )

    for _, r in baseline_df.iterrows():
        bx = r["token_cost"] if pd.notna(r["token_cost"]) else r["cost"]
        by = r["accuracy"]
        plt.scatter(bx, by, s=65)
        plt.text(bx + 0.01, by, r["method"].upper(), fontsize=8)

    plt.xlabel("Normalized LLM Token Cost")
    plt.ylabel("Accuracy")
    plt.title("Pareto Frontier: Accuracy vs Cost")
    plt.legend()

    savefig("fig_pareto")


# =====================================================
# 2. METHOD COMPARISON
# =====================================================
methods = []
acc_vals = []
cost_vals = []

if best is not None:
    methods.append("PROPOSED")
    acc_vals.append(best["accuracy"])
    cost_vals.append(best["token_cost"])

for _, r in baseline_df.iterrows():
    methods.append(r["method"].upper())
    acc_vals.append(r["accuracy"])
    cost_vals.append(r["token_cost"])

x = np.arange(len(methods))

fig, ax1 = plt.subplots(figsize=(9, 5))

bar_colors = []
for m in methods:
    if m == "PROPOSED":
        bar_colors.append(COLORS["proposed"])
    elif m == "LLM":
        bar_colors.append(COLORS["llm"])
    elif m == "SLM":
        bar_colors.append(COLORS["slm"])
    else:
        bar_colors.append("#BBBBBB")

bars = ax1.bar(x, acc_vals, color=bar_colors)

for i, v in enumerate(acc_vals):
    ax1.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

ax1.set_ylabel("Accuracy")

ax2 = ax1.twinx()
ax2.plot(x, cost_vals, marker="o", linewidth=2, color=COLORS["dark"])

for i, v in enumerate(cost_vals):
    ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

ax2.set_ylabel("Token Cost")

plt.xticks(x, methods, rotation=20)
plt.title("Method Comparison")

savefig("fig_comparison")


# =====================================================
# 3. LAMBDA ANALYSIS
# =====================================================
if len(main_df) > 0:

    fig, axs = plt.subplots(2, 2, figsize=(10, 8))

    panels = [
        ("accuracy", "Accuracy"),
        ("token_cost", "Token Cost"),
        ("recall", "Recall"),
        ("precision", "Precision")
    ]

    for ax, (col, title) in zip(axs.flat, panels):

        vals = main_df[col].fillna(main_df["cost"]).values

        ax.plot(main_df["lambda"], vals,
                marker="o", linewidth=2,
                color=COLORS["proposed"])

        if best is not None:
            ax.axvline(best["lambda"], linestyle="--", linewidth=1)

        ax.set_title(title)
        ax.set_xlabel("λ")

    savefig("fig_lambda_metrics")


# =====================================================
# 4. EFFICIENCY CURVE
# =====================================================
if "slm" in baseline_df["method"].values and len(main_df) > 0:

    slm_acc = baseline_df[
        baseline_df["method"] == "slm"
    ]["accuracy"].values[0]

    cost_x = main_df["token_cost"].fillna(main_df["cost"]).values
    eff = (main_df["accuracy"].values - slm_acc) / (cost_x + 1e-8)

    plt.figure(figsize=(6, 5))
    plt.plot(cost_x, eff, marker="o",
             linewidth=2, color=COLORS["proposed"])

    plt.xlabel("Token Cost")
    plt.ylabel("Accuracy Gain / Cost")
    plt.title("Efficiency Curve")

    savefig("fig_efficiency")


# =====================================================
# 5. LATENCY VS ACCURACY
# =====================================================
plot_df = df.dropna(subset=["accuracy", "latency"])

if len(plot_df) > 0:

    plt.figure(figsize=(7, 5))

    for _, r in plot_df.iterrows():
        plt.scatter(r["latency"], r["accuracy"], s=60)
        plt.text(r["latency"] + 0.002,
                 r["accuracy"],
                 r["method"].upper(),
                 fontsize=8)

    plt.xlabel("Latency (sec/sample)")
    plt.ylabel("Accuracy")
    plt.title("Latency vs Accuracy")

    savefig("fig_latency_accuracy")


# =====================================================
# 6. PRECISION RECALL
# =====================================================
pr_df = main_df.dropna(subset=["precision", "recall"])

if len(pr_df) > 0:

    plt.figure(figsize=(6, 5))

    plt.plot(pr_df["recall"], pr_df["precision"],
             marker="o", linewidth=2,
             color=COLORS["proposed"])

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision Recall Tradeoff")

    savefig("fig_precision_recall")


# =====================================================
# 7. ORACLE GAP
# =====================================================
gap_df = main_df.dropna(subset=["gap"])

if len(gap_df) > 0:

    plt.figure(figsize=(6, 5))

    x = gap_df["token_cost"].fillna(gap_df["cost"])
    y = gap_df["gap"]

    plt.plot(x, y, marker="o",
             linewidth=2, color=COLORS["proposed"])

    plt.xlabel("Token Cost")
    plt.ylabel("Oracle Gap")
    plt.title("Gap to Oracle")

    savefig("fig_oracle_gap")


# =====================================================
# 8. ROUTING BEHAVIOR
# =====================================================
print("📊 Generating routing behavior plot...")

train, val, test, corpus = prepare_data(42)

retriever = Retriever()
retriever.build_index(corpus)

rag = RAG(retriever, Generator())

slm = NLIJudge()
llm = LLMJudge("llm_cache.json")

rag_cache = load_cache("rag_cache.json")
slm_cache = load_cache("slm_cache.json")

router = Router()
router.fit(train, rag, slm, llm, rag_cache, slm_cache)

best_lambda = best["lambda"] if best is not None else 0.5

entails = []
uncerts = []
routes = []

for item in test:

    q = item["question"]
    out = rag.forward(q)

    entail, unc = slm.score_batch([q], [out["ctx"]], [out["ans"]])
    entail = float(entail[0])
    unc = float(unc[0])

    feat = router.feat(out["sims"], out["ans_len"], entail, unc)
    use_llm = router.route(feat, best_lambda)

    entails.append(entail)
    uncerts.append(unc)
    routes.append(int(use_llm))

entails = np.array(entails)
uncerts = np.array(uncerts)
routes = np.array(routes)

np.random.seed(42)
entails_j = entails + np.random.normal(0, 0.005, len(entails))
uncerts_j = uncerts + np.random.normal(0, 0.005, len(uncerts))

plt.figure(figsize=(6, 5))

plt.scatter(
    entails_j[routes == 0],
    uncerts_j[routes == 0],
    alpha=0.7,
    s=22,
    label="SLM Route"
)

plt.scatter(
    entails_j[routes == 1],
    uncerts_j[routes == 1],
    alpha=0.8,
    s=28,
    label="LLM Route"
)

thr = np.percentile(entails, 60)

plt.axvline(thr, linestyle="--", linewidth=1)

plt.xlabel("Entailment Score")
plt.ylabel("Uncertainty")
plt.title("Routing Decisions")
plt.legend()

savefig("fig_routing_behavior")


# =====================================================
# TABLE EXPORTS
# =====================================================
print("📄 Exporting all CSV tables...")

# Save tables
main_df[["lambda", "accuracy", "cost"]].to_csv(
    "table_lambda.csv", index=False
)

main_df[[
    "lambda", "accuracy", "cost",
    "token_cost", "recall",
    "precision", "gap"
]].to_csv(
    "table_lambda_metrics.csv", index=False
)

baseline_df.to_csv("table_baselines.csv", index=False)

best_df.to_csv("table_summary_best.csv", index=False)

ablation_df.to_csv("table_ablation.csv", index=False)

# efficiency table
if len(main_df) > 0:
    temp = main_df.copy()
    temp["efficiency"] = temp["accuracy"] / (temp["token_cost"] + 1e-8)
    temp[[
        "lambda", "accuracy",
        "token_cost", "efficiency"
    ]].to_csv("table_efficiency.csv", index=False)

# comparison table
comp_rows = []

if best is not None:
    comp_rows.append({
        "Method": "PROPOSED",
        "Accuracy": best["accuracy"],
        "Cost": best["token_cost"]
    })

for _, r in baseline_df.iterrows():
    comp_rows.append({
        "Method": r["method"].upper(),
        "Accuracy": r["accuracy"],
        "Cost": r["token_cost"]
    })

pd.DataFrame(comp_rows).to_csv(
    "table_comparison.csv", index=False
)

# =====================================================
# FAILURE ANALYSIS
# =====================================================
failure_rows = []
hard_rows = []

for item in test:

    q = item["question"]
    gt = item["answer"]

    out = rag.forward(q)

    gt_label = int(f1_score(out["ans"], gt) > 0.3)

    entail, unc = slm.score_batch([q], [out["ctx"]], [out["ans"]])
    entail = float(entail[0])
    unc = float(unc[0])

    slm_pred = int((entail > 0.4) and (unc < 0.35))
    llm_pred = llm.judge_cached(q, out["ctx"], out["ans"])

    feat = router.feat(out["sims"], out["ans_len"], entail, unc)
    use_llm = router.route(feat, best_lambda)

    final_pred = llm_pred if use_llm else slm_pred

    if final_pred != gt_label:
        failure_rows.append({
            "question": q,
            "ground_truth": gt_label,
            "prediction": final_pred,
            "slm_pred": slm_pred,
            "llm_pred": llm_pred,
            "used_llm": use_llm
        })

    if slm_pred != llm_pred:
        hard_rows.append({
            "question": q,
            "slm_pred": slm_pred,
            "llm_pred": llm_pred,
            "router_used_llm": use_llm,
            "ground_truth": gt_label
        })

pd.DataFrame(failure_rows).to_csv(
    "table_failure_analysis.csv", index=False
)

pd.DataFrame(hard_rows).to_csv(
    "table_hard_cases.csv", index=False
)

print("✅ ALL figures + ALL old/new tables generated.")