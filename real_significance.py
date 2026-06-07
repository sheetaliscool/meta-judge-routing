# ==============================================================
# MULTI-SEED REAL SIGNIFICANCE TEST
# --------------------------------------------------------------
# Evaluates significance across multiple random seeds.
# ==============================================================

import numpy as np
import pandas as pd
import random
from scipy.stats import chi2, binomtest

from data import prepare_data
from rag import Retriever, Generator, RAG
from judges import LLMJudge, NLIJudge, Router, make_key
from metrics import f1_score
from cache_utils import load_cache, save_cache

# ==============================================================
# CONFIG
# ==============================================================

SEEDS = [0, 1, 2]
LAMBDA = 0.30
BOOTSTRAP_ITERS = 10000
PERM_ITERS = 10000

random.seed(42)
np.random.seed(42)

# ==============================================================
# STATS FUNCTIONS
# ==============================================================

def acc(x):
    return float(np.mean(x))

def mcnemar(a, b):
    b01 = np.sum((a == 0) & (b == 1))
    b10 = np.sum((a == 1) & (b == 0))
    n = b01 + b10

    if n == 0:
        return 1.0, int(b01), int(b10)

    stat = ((abs(b01 - b10) - 1) ** 2) / n
    p = 1 - chi2.cdf(stat, 1)
    return float(p), int(b01), int(b10)

def exact_paired(a, b):
    b01 = np.sum((a == 0) & (b == 1))
    b10 = np.sum((a == 1) & (b == 0))
    n = b01 + b10
    if n == 0:
        return 1.0
    return float(binomtest(min(b01, b10), n=n, p=0.5).pvalue)

def bootstrap_diff(a, b, iters=10000):
    n = len(a)
    vals = []
    for _ in range(iters):
        idx = np.random.randint(0, n, n)
        vals.append(np.mean(a[idx]) - np.mean(b[idx]))
    vals = np.array(vals)
    return (
        float(np.mean(vals)),
        float(np.percentile(vals, 2.5)),
        float(np.percentile(vals, 97.5)),
    )

def permutation(a, b, iters=10000):
    obs = abs(np.mean(a) - np.mean(b))
    cnt = 0

    for _ in range(iters):
        aa = a.copy()
        bb = b.copy()

        mask = np.random.rand(len(a)) < 0.5

        tmp = aa[mask].copy()
        aa[mask] = bb[mask]
        bb[mask] = tmp

        diff = abs(np.mean(aa) - np.mean(bb))
        if diff >= obs:
            cnt += 1

    return cnt / iters

# ==============================================================
# MAIN LOOP
# ==============================================================

all_slm = []
all_llm = []
all_hybrid = []

seed_rows = []

rag_cache = load_cache("rag_cache.json")
slm_cache = load_cache("slm_cache.json")
llm = LLMJudge("llm_cache.json")

for seed in SEEDS:

    print(f"\n========== Running Seed {seed} ==========")

    train, val, test, corpus = prepare_data(seed)

    retriever = Retriever()
    retriever.build_index(corpus)

    rag = RAG(retriever, Generator())
    slm = NLIJudge()
    router = Router()

    print("Training router...")
    router.fit(train, rag, slm, llm, rag_cache, slm_cache)

    rows = []

    for item in test:

        q = item["question"]
        gt_answer = item["answer"]

        q_key = make_key(q)

        # -----------------------------------------
        # RAG CACHE
        # -----------------------------------------
        if q_key not in rag_cache:
            out_raw = rag.forward(q)
            rag_cache[q_key] = {
                "ctx": out_raw["ctx"],
                "sims": out_raw["sims"].tolist(),
                "ans": out_raw["ans"],
                "ans_len": out_raw["ans_len"],
                "ctx_str": " ".join(out_raw["ctx"][:3])[:500]
            }

        out = rag_cache[q_key]

        # -----------------------------------------
        # Ground truth label
        # -----------------------------------------
        gt = int(f1_score(out["ans"], gt_answer) > 0.3)

        # -----------------------------------------
        # SLM CACHE
        # -----------------------------------------
        skey = make_key(q, out["ans"])

        if skey not in slm_cache:
            entail_arr, unc_arr = slm.score_batch(
                [q], [out["ctx"]], [out["ans"]]
            )

            slm_cache[skey] = {
                "entail": float(entail_arr[0]),
                "unc": float(unc_arr[0])
            }

        entail = slm_cache[skey]["entail"]
        unc = slm_cache[skey]["unc"]

        slm_pred = int((entail > 0.4) and (unc < 0.35))

        # -----------------------------------------
        # LLM Judge
        # -----------------------------------------
        llm_pred = int(llm.judge_cached(q, out["ctx"], out["ans"]))

        # -----------------------------------------
        # Router
        # -----------------------------------------
        feat = router.feat(out["sims"], out["ans_len"], entail, unc)
        use_llm = int(router.route(feat, LAMBDA))

        hybrid_pred = llm_pred if use_llm else slm_pred

        rows.append({
            "gt": gt,
            "slm": slm_pred,
            "llm": llm_pred,
            "hy": hybrid_pred
        })

    df = pd.DataFrame(rows)

    gt = df["gt"].values

    slm_correct = (df["slm"].values == gt).astype(int)
    llm_correct = (df["llm"].values == gt).astype(int)
    hy_correct  = (df["hy"].values == gt).astype(int)

    seed_rows.append({
        "Seed": seed,
        "SLM": acc(slm_correct),
        "LLM": acc(llm_correct),
        "Hybrid": acc(hy_correct)
    })

    all_slm.extend(slm_correct.tolist())
    all_llm.extend(llm_correct.tolist())
    all_hybrid.extend(hy_correct.tolist())

# save caches
save_cache(rag_cache, "rag_cache.json")
save_cache(slm_cache, "slm_cache.json")
llm.save()

# ==============================================================
# PER-SEED SUMMARY
# ==============================================================

seed_df = pd.DataFrame(seed_rows)

print("\n================ PER-SEED RESULTS ================\n")
print(seed_df.to_string(index=False))

print("\nMean ± Std")
print(f"SLM    : {seed_df['SLM'].mean():.4f} ± {seed_df['SLM'].std():.4f}")
print(f"LLM    : {seed_df['LLM'].mean():.4f} ± {seed_df['LLM'].std():.4f}")
print(f"Hybrid : {seed_df['Hybrid'].mean():.4f} ± {seed_df['Hybrid'].std():.4f}")

# ==============================================================
# AGGREGATE SIGNIFICANCE
# ==============================================================

all_slm = np.array(all_slm)
all_llm = np.array(all_llm)
all_hybrid = np.array(all_hybrid)

comparisons = [
    ("Hybrid vs SLM", all_hybrid, all_slm),
    ("Hybrid vs LLM", all_hybrid, all_llm),
]

results = []

for name, A, B in comparisons:

    p_mc, b01, b10 = mcnemar(A, B)
    p_ex = exact_paired(A, B)
    diff, lo, hi = bootstrap_diff(A, B, BOOTSTRAP_ITERS)
    p_perm = permutation(A, B, PERM_ITERS)

    results.append({
        "Comparison": name,
        "Acc_A": round(acc(A), 4),
        "Acc_B": round(acc(B), 4),
        "Diff": round(diff, 4),
        "CI_Low": round(lo, 4),
        "CI_High": round(hi, 4),
        "McNemar_p": p_mc,
        "Exact_p": p_ex,
        "Perm_p": p_perm,
        "Disc_Awrong_Bright": b01,
        "Disc_Aright_Bwrong": b10
    })

res = pd.DataFrame(results)

print("\n================ MULTI-SEED SIGNIFICANCE ================\n")
print(res.to_string(index=False))

res.to_csv("multiseed_significance_results.csv", index=False)

# ==============================================================
# IEEE TABLE
# ==============================================================

print("\n================ IEEE LATEX TABLE ================\n")

print(r"\begin{table}[t]")
print(r"\centering")
print(r"\caption{Multi-seed statistical significance analysis aggregated across three random seeds.}")
print(r"\begin{tabular}{lccc}")
print(r"\hline")
print(r"Comparison & McNemar $p$ & Acc. Diff. & 95\% CI \\")
print(r"\hline")

for _, r in res.iterrows():

    p = r["McNemar_p"]

    if p < 0.001:
        ptxt = r"$<0.001$"
    else:
        ptxt = f"${p:.3f}$"

    print(
        f'{r["Comparison"]} & {ptxt} & '
        f'{r["Diff"]:+.3f} & '
        f'[{r["CI_Low"]:.3f}, {r["CI_High"]:.3f}] \\\\'
    )

print(r"\hline")
print(r"\end{tabular}")
print(r"\label{tab:multiseed_significance}")
print(r"\end{table}")

print("\nSaved: multiseed_significance_results.csv")