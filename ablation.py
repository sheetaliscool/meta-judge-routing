import numpy as np
import random
import time
import json
import io
import sys
import re

from data import prepare_data
from rag import Retriever, Generator, RAG
from judges import LLMJudge, NLIJudge, Router
from experiment import run
from cache_utils import load_cache, save_cache

from significance_test import mcnemar_test, paired_bootstrap


# -------------------------
# HELPER: CAPTURE PRINTED METRICS
# -------------------------
def run_with_logging(*args, **kwargs):
    buffer = io.StringIO()
    sys_stdout = sys.stdout
    sys.stdout = buffer

    returned = run(*args, **kwargs)

    sys.stdout = sys_stdout
    output = buffer.getvalue()

    # backward + forward compatible
    if len(returned) == 3:
        acc, cost, gap = returned
        token_cost = None
        latency_ret = None
    else:
        acc, cost, gap, token_cost, latency_ret = returned

    def extract(pattern):
        match = re.search(pattern, output)
        return float(match.group(1)) if match else None

    extra = {
        "exact_match": extract(r"Exact Match\s*:\s*([0-9.]+)"),
        "recall": extract(r"Recall.*:\s*([0-9.]+)"),
        "precision": extract(r"Precision.*:\s*([0-9.]+)"),
        "fpr": extract(r"False Pos Rate\s*:\s*([0-9.]+)"),
        "latency": extract(r"Latency/sample\s*:\s*([0-9.]+)"),
        "token_cost": extract(r"Token Cost\s*:\s*([0-9.]+)")
    }

    # fallback from return values if print parse missing
    if extra["latency"] is None and latency_ret is not None:
        extra["latency"] = latency_ret

    if extra["token_cost"] is None and token_cost is not None:
        extra["token_cost"] = token_cost

    return acc, cost, gap, extra


# -------------------------
# ABLATION MODES
# -------------------------
ABLATIONS = {
    "best_config": {"use_router": True, "use_unc": True},
    "no_uncertainty": {"use_router": True, "use_unc": False},
    "slm_only": {"use_router": False},
}


# -------------------------
# ROUTER MOD
# -------------------------
class AblationRouter(Router):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def feat(self, sims, ans_len, entail, uncertainty):
        if not self.config.get("use_unc", True):
            uncertainty = 0.0
        return super().feat(sims, ans_len, entail, uncertainty)


# -------------------------
# MAIN
# -------------------------
def run_ablation(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    train, val, test, corpus = prepare_data(seed)

    retriever = Retriever()
    retriever.build_index(corpus)

    rag = RAG(retriever, Generator())

    slm = NLIJudge()
    llm = LLMJudge("llm_cache.json")

    rag_cache = load_cache("rag_cache.json")
    slm_cache = load_cache("slm_cache.json")

    results = []

    print("\n===== ABLATION STUDY =====\n")

    # =========================
    # λ TUNING
    # =========================
    candidate_lambdas = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]

    router = AblationRouter({"use_router": True, "use_unc": True})
    router.fit(train, rag, slm, llm, rag_cache, slm_cache)

    best_lam = None
    best_score = -1

    for lam in candidate_lambdas:

        acc, cost, gap, extra = run_with_logging(
            val, rag, slm, llm, router,
            rag_cache, slm_cache,
            mode="hybrid", lam=lam
        )

        score = acc - lam * cost

        if score > best_score:
            best_score = score
            best_lam = lam

    print(f"\n✅ Selected λ = {best_lam}\n")

    # =========================
    # FINAL EVAL
    # =========================
    acc, cost, gap, extra = run_with_logging(
        test, rag, slm, llm, router,
        rag_cache, slm_cache,
        mode="hybrid", lam=best_lam
    )

    print(f"BEST λ={best_lam:.2f} | acc={acc:.3f} | cost={cost:.3f}")

    results.append({
        "method": "best_final",
        "lambda": best_lam,
        "accuracy": acc,
        "cost": cost,
        "gap": gap,
        **extra
    })

    best_acc = acc
    best_cost = cost

    # =========================
    # ABLATION
    # =========================
    lambdas = [0.15,0.2,0.3,0.4,0.5]

    for name, config in ABLATIONS.items():

        print(f"\n🔬 Running: {name}")

        if config.get("use_router", True):
            router = AblationRouter(config)
            router.fit(train, rag, slm, llm, rag_cache, slm_cache)
            mode = "hybrid"
        else:
            router = None
            mode = "slm"

        for lam in lambdas:

            acc, cost, gap, extra = run_with_logging(
                test, rag, slm, llm, router,
                rag_cache, slm_cache,
                mode, lam=lam
            )

            results.append({
                "method": name,
                "lambda": lam,
                "accuracy": acc,
                "cost": cost,
                "gap": gap,
                **extra
            })

    # =========================
    # BASELINES
    # =========================
    print("\n===== BASELINES =====\n")

    baseline_results = {}

    for mode in ["slm", "llm", "random", "uncertainty", "threshold"]:
        acc, cost, gap, extra = run_with_logging(
            test, rag, slm, llm, None,
            rag_cache, slm_cache,
            mode, lam=0.5
        )

        baseline_results[mode.upper()] = (acc, cost)

        print(f"{mode.upper():12} | acc={acc:.3f} | cost={cost:.3f}")

        results.append({
            "method": mode,
            "lambda": None,
            "accuracy": acc,
            "cost": cost,
            "gap": gap,
            **extra
        })

    # =========================
    # COMPARISON TABLE
    # =========================
    print("\n===== COMPARISON TABLE =====\n")

    print(f"{'METHOD':15} | {'ACC (%)':10} | {'COST':6}")
    print("-" * 40)

    print(f"{'OURS':15} | {best_acc*100:8.1f}% | {best_cost:.2f}")

    for name, (a, c) in baseline_results.items():
        print(f"{name:15} | {a*100:8.1f}% | {c:.2f}")

    # =========================
    # SAVE RESULTS
    # =========================
    with open("full_results.json", "w") as f:
        json.dump(results, f, indent=2)

    frontier = [
        {
            "cost": r["cost"],
            "acc": r["accuracy"],
            "lambda": r["lambda"],
            "token_cost": r.get("token_cost", None)
        }
        for r in results if r["method"] == "best_config"
    ]

    with open("frontier.json", "w") as f:
        json.dump(frontier, f, indent=2)

    print("\n💾 Saved full_results.json + frontier.json")

    # Save cache files
    save_cache(rag_cache, "rag_cache.json")
    save_cache(slm_cache, "slm_cache.json")
    llm.save()

    # =========================
    # SIGNIFICANCE TESTS
    # =========================
    print("\n===== SIGNIFICANCE TESTS =====\n")

    router = AblationRouter({"use_router": True, "use_unc": True})
    router.fit(train, rag, slm, llm, rag_cache, slm_cache)

    preds_final, preds_slm, preds_llm, gts = [], [], [], []

    from metrics import f1_score

    for item in test:
        q = item["question"]
        gt = item["answer"]

        out = rag.forward(q)

        gt_label = int(f1_score(out["ans"], gt) > 0.3)

        entail, unc = slm.score_batch([q], [out["ctx"]], [out["ans"]])
        entail, unc = entail[0], unc[0]

        slm_pred = int((entail > 0.4) and (unc < 0.35))
        llm_pred = llm.judge_cached(q, out["ctx"], out["ans"])

        feat = router.feat(out["sims"], out["ans_len"], entail, unc)
        use_llm = router.route(feat, best_lam)

        final_pred = llm_pred if use_llm else slm_pred

        preds_final.append(final_pred)
        preds_slm.append(slm_pred)
        preds_llm.append(llm_pred)
        gts.append(gt_label)

    preds_final = np.array(preds_final)
    preds_slm = np.array(preds_slm)
    preds_llm = np.array(preds_llm)
    gts = np.array(gts)

    stat, p = mcnemar_test(preds_final, preds_slm, gts)
    diff, ci, p_boot = paired_bootstrap(preds_final, preds_slm, gts)

    print("📊 Router vs SLM")
    print(f"McNemar p={p:.5f}")
    print(f"Bootstrap Δ={diff:.4f}, CI={ci}, p={p_boot:.5f}\n")

    stat, p = mcnemar_test(preds_final, preds_llm, gts)
    diff, ci, p_boot = paired_bootstrap(preds_final, preds_llm, gts)

    print("📊 Router vs LLM")
    print(f"McNemar p={p:.5f}")
    print(f"Bootstrap Δ={diff:.4f}, CI={ci}, p={p_boot:.5f}\n")

    return results


if __name__ == "__main__":
    run_ablation()