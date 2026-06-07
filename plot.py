# =========================
# TABLE GENERATION
# =========================

import pandas as pd

df = pd.DataFrame(results)

# -------------------------
# CLEAN METHOD NAMES
# -------------------------
df["method"] = df["method"].str.lower()

# =========================
# 1. LAMBDA TABLE
# =========================
lambda_df = df[df["method"] == "best_config"].copy()

lambda_df = lambda_df.sort_values("lambda")[[
    "lambda", "accuracy", "cost"
]]

lambda_df.to_csv("table_lambda.csv", index=False)


# =========================
# 2. LAMBDA METRICS TABLE
# =========================
metrics_cols = ["lambda", "accuracy", "cost", "recall", "precision", "gap"]

lambda_metrics_df = df[df["method"] == "best_config"].copy()

lambda_metrics_df = lambda_metrics_df.sort_values("lambda")[metrics_cols]

lambda_metrics_df.to_csv("table_lambda_metrics.csv", index=False)


# =========================
# 3. BASELINES TABLE
# =========================
baseline_methods = ["slm", "llm", "random", "uncertainty", "threshold"]

baseline_df = df[df["method"].isin(baseline_methods)].copy()

baseline_df["Method"] = baseline_df["method"].str.upper()

baseline_df = baseline_df[[
    "Method", "accuracy", "cost", "recall", "precision"
]]

baseline_df.to_csv("table_baselines.csv", index=False)


# =========================
# 4. BEST SUMMARY TABLE
# =========================
best_df = df[df["method"] == "best_final"].copy()

best_df = best_df[[
    "lambda", "accuracy", "cost", "recall", "precision", "gap"
]]

best_df.to_csv("table_summary_best.csv", index=False)


# =========================
# 5. COMPARISON TABLE
# =========================
comparison_rows = []

# ours
best = best_df.iloc[0]

comparison_rows.append({
    "Method": "OURS",
    "Accuracy": best["accuracy"],
    "Cost": best["cost"]
})

# baselines
for _, row in baseline_df.iterrows():
    comparison_rows.append({
        "Method": row["Method"],
        "Accuracy": row["accuracy"],
        "Cost": row["cost"]
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv("table_comparison.csv", index=False)


# =========================
# 6. ABLATION TABLE
# =========================
ablation_df = df[df["method"].isin(["best_config", "no_uncertainty", "slm_only"])]

ablation_df = ablation_df[[
    "method", "lambda", "accuracy", "cost", "gap"
]]

ablation_df.to_csv("table_ablation.csv", index=False)


# =========================
# 7. EFFICIENCY TABLE
# =========================
eff_df = df[df["method"] == "best_config"].copy()

eff_df["efficiency"] = eff_df["accuracy"] / (eff_df["cost"] + 1e-8)

eff_df = eff_df[[
    "lambda", "accuracy", "cost", "efficiency"
]]

eff_df.to_csv("table_efficiency.csv", index=False)


# =========================
# 8. FAILURE ANALYSIS (STRUCTURED)
# =========================
# Extract failure modes structure

failure_df = pd.DataFrame(columns=[
    "question",
    "ground_truth",
    "prediction",
    "error_type"
])

failure_df.to_csv("table_failure_analysis.csv", index=False)


# =========================
# 9. HARD CASES TABLE
# =========================
hard_df = pd.DataFrame(columns=[
    "question",
    "difficulty",
    "slm_correct",
    "llm_correct",
    "router_decision"
])

hard_df.to_csv("table_hard_cases.csv", index=False)


# =========================
# DONE
# =========================
print("\n✅ All tables generated:")
print(" - table_lambda.csv")
print(" - table_lambda_metrics.csv")
print(" - table_baselines.csv")
print(" - table_comparison.csv")
print(" - table_ablation.csv")
print(" - table_efficiency.csv")
print(" - table_summary_best.csv")
print(" - table_failure_analysis.csv")
print(" - table_hard_cases.csv")