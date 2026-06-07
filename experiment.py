import numpy as np
import random
import time

from data import prepare_data
from rag import Retriever, Generator, RAG
from judges import LLMJudge, NLIJudge, Router
from metrics import f1_score, exact_match
from cache_utils import load_cache, save_cache
from judges import make_key

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from transformers.utils import logging
logging.set_verbosity_error()


# -------------------------
# TOKEN ESTIMATION
# -------------------------
def estimate_tokens(text):
    if text is None:
        return 0
    return max(1, int(len(str(text).split()) * 1.3))


# -------------------------
# CORE RUN
# -------------------------
def run(test, rag, slm, llm, router, rag_cache, slm_cache, mode, lam):

    results = []
    cost = 0

    # NEW METRICS
    total_llm_tokens = 0
    full_llm_tokens = 0

    start = time.time()
    total = len(test)

    print(f"\n🚀 Running {mode.upper()} on {total} samples\n")

    BATCH_SIZE = 8

    for i in range(0, total, BATCH_SIZE):

        batch = test[i:i+BATCH_SIZE]

        questions = [item["question"] for item in batch]
        gts = [item["answer"] for item in batch]

        q_keys = [make_key(q) for q in questions]

        # -------------------------
        # RAG (BATCHED)
        # -------------------------
        missing_idx = [j for j, k in enumerate(q_keys) if k not in rag_cache]

        if missing_idx:
            new_qs = [questions[j] for j in missing_idx]
            outputs = rag.forward_batch(new_qs)

            for idx, out_raw in zip(missing_idx, outputs):
                rag_cache[q_keys[idx]] = {
                    "ctx": out_raw["ctx"],
                    "sims": out_raw["sims"].tolist(),
                    "ans": out_raw["ans"],
                    "ans_len": out_raw["ans_len"],
                    "ctx_str": out_raw["ctx_str"]
                }

        batch_out = [rag_cache[k] for k in q_keys]

        # -------------------------
        # SLM (BATCHED)
        # -------------------------
        slm_missing = []
        slm_inputs = []

        for j, (q, out) in enumerate(zip(questions, batch_out)):
            key = make_key(q, out["ans"])
            if key not in slm_cache:
                slm_missing.append((j, key))
                slm_inputs.append((q, out))

        if slm_missing:
            qs = [questions[j] for j, _ in slm_missing]
            ctxs = [batch_out[j]["ctx"] for j, _ in slm_missing]
            ans = [batch_out[j]["ans"] for j, _ in slm_missing]

            entail_batch, unc_batch = slm.score_batch(qs, ctxs, ans)

            for (j, key), e, u in zip(slm_missing, entail_batch, unc_batch):
                slm_cache[key] = {"entail": float(e), "unc": float(u)}

        # -------------------------
        # PER SAMPLE (LOGIC SAME)
        # -------------------------
        for j, (q, gt, out) in enumerate(zip(questions, gts, batch_out)):

            idx_now = i + j + 1

            if idx_now % 20 == 0:
                print(f"📈 Progress: {idx_now}/{total}")

            gt_label = int(f1_score(out["ans"], gt) > 0.3)
            em = exact_match(out["ans"], gt)

            slm_key = make_key(q, out["ans"])
            entail = slm_cache[slm_key]["entail"]
            unc = slm_cache[slm_key]["unc"]

            slm_pred = (entail > 0.4) and (unc < 0.35)

            # -------------------------
            # TOKEN COUNT BASELINE
            # -------------------------
            ctx_str = out["ctx_str"]

            sample_tokens = (
                estimate_tokens(q) +
                estimate_tokens(ctx_str) +
                estimate_tokens(out["ans"]) +
                2  # yes/no output approx
            )

            full_llm_tokens += sample_tokens

            # -------------------------
            # LLM CACHE
            # -------------------------
            llm_key = make_key(q, out["ans"], ctx_str)

            if llm_key in llm.cache:
                llm_pred = llm.cache[llm_key]
            else:
                llm_pred = llm.judge_cached(q, out["ctx"], out["ans"])

            used_llm = 0

            # -------------------------
            # ROUTING
            # -------------------------
            if mode == "slm":
                pred = slm_pred

            elif mode == "llm":
                pred = llm_pred
                cost += 1
                used_llm = 1
                total_llm_tokens += sample_tokens

            elif mode == "random":
                if random.random() < 0.3:
                    pred = llm_pred
                    cost += 1
                    used_llm = 1
                    total_llm_tokens += sample_tokens
                else:
                    pred = slm_pred

            elif mode == "uncertainty":
                if unc > 0.3:
                    pred = llm_pred
                    cost += 1
                    used_llm = 1
                    total_llm_tokens += sample_tokens
                else:
                    pred = slm_pred

            elif mode == "threshold":
                if entail > 0.6:
                    pred = slm_pred
                else:
                    pred = llm_pred
                    cost += 1
                    used_llm = 1
                    total_llm_tokens += sample_tokens

            else:  # hybrid
                feat = router.feat(out["sims"], out["ans_len"], entail, unc)
                decision = router.route(feat, lam)

                if decision:
                    pred = llm_pred
                    cost += 1
                    used_llm = 1
                    total_llm_tokens += sample_tokens
                else:
                    pred = slm_pred

            results.append({
                "gt": gt_label,
                "em": em,
                "slm": slm_pred,
                "llm": llm_pred,
                "final": pred,
                "used_llm": used_llm
            })

    # -------------------------
    # METRICS
    # -------------------------
    gts = np.array([r["gt"] for r in results])
    final = np.array([r["final"] for r in results])
    slm_arr = np.array([r["slm"] for r in results])
    llm_arr = np.array([r["llm"] for r in results])
    used = np.array([r["used_llm"] for r in results])
    ems = np.array([r["em"] for r in results])

    acc = np.mean(final == gts)
    em_score = np.mean(ems)
    cost_frac = np.mean(used)

    slm_correct = (slm_arr == gts)
    llm_correct = (llm_arr == gts)

    oracle_acc = np.mean(np.maximum(slm_correct, llm_correct))
    oracle_gap = oracle_acc - acc

    hard = (slm_correct == 0) & (llm_correct == 1)
    easy = (slm_correct == 1)

    recall_hard = np.sum((used == 1) & hard) / (np.sum(hard) + 1e-6)
    precision_llm = np.sum((used == 1) & hard) / (np.sum(used) + 1e-6)
    fpr = np.sum((used == 1) & easy) / (np.sum(easy) + 1e-6)

    llm_acc = np.mean(llm_correct)
    relative = acc / (llm_acc + 1e-6)

    latency = (time.time() - start) / total

    # -------------------------
    # REAL COST METRICS
    # -------------------------
    token_cost = total_llm_tokens / (full_llm_tokens + 1e-8)
    speedup = 1.0 / (cost_frac + 1e-8) if cost_frac > 0 else 999.0

    print(f"\n📊 RESULTS ({mode})")
    print(f"Accuracy           : {acc*100:.1f}%")
    print(f"Exact Match        : {em_score*100:.1f}%")
    print(f"Cost               : {cost_frac:.2f}")
    print(f"Token Cost         : {token_cost:.2f}")
    print(f"Relative LLM Perf  : {relative:.2f}")
    print(f"Oracle Gap         : {oracle_gap:.3f}")
    print(f"Recall (Hard)      : {recall_hard*100:.1f}%")
    print(f"Precision (LLM)    : {precision_llm*100:.1f}%")
    print(f"False Pos Rate     : {fpr*100:.1f}%")
    print(f"Latency/sample     : {latency:.3f}s")
    print(f"Speedup (approx)   : {speedup:.2f}x")

    # backward compatible first 3 values preserved
    return acc, cost_frac, oracle_gap, token_cost, latency


# -------------------------
# MULTI-SEED
# -------------------------
def multi_seed(seeds, mode, lam):

    accs, costs = [], []
    token_costs, latencies = [], []

    print("\n🔁 Loading caches...")
    rag_cache = load_cache("rag_cache.json")
    slm_cache = load_cache("slm_cache.json")

    llm = None

    for s in seeds:
        print(f"\n🌱 Running seed {s}")
        random.seed(s)
        np.random.seed(s)

        train, val, test, corpus = prepare_data(s)
        print("📚 Data prepared")

        retriever = Retriever()
        retriever.build_index(corpus)
        print("🔎 Retriever index built")

        rag = RAG(retriever, Generator())

        slm = NLIJudge()
        llm = LLMJudge("llm_cache.json")

        router = Router()
        print("🧠 Training router...")
        router.fit(train, rag, slm, llm, rag_cache, slm_cache)

        acc, cost, gap, token_cost, latency = run(
            test, rag, slm, llm, router,
            rag_cache, slm_cache, mode, lam
        )

        accs.append(acc)
        costs.append(cost)
        token_costs.append(token_cost)
        latencies.append(latency)

    print("\n💾 Saving caches...")
    save_cache(rag_cache, "rag_cache.json")
    save_cache(slm_cache, "slm_cache.json")

    if llm is not None:
        llm.save()

    return (
        np.mean(accs),
        np.std(accs),
        np.mean(costs),
        np.mean(token_costs),
        np.mean(latencies)
    )


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":

    seeds = [0, 1, 2]

    print("\n===== BASELINES =====\n")

    for mode in ["slm", "llm", "random", "uncertainty", "threshold"]:
        acc, std, cost, tcost, lat = multi_seed(seeds, mode, 0.5)

        print(
            f"{mode.upper():12} | "
            f"{acc:.3f} ± {std:.3f} | "
            f"cost={cost:.3f} | "
            f"token={tcost:.3f} | "
            f"lat={lat:.3f}s"
        )

    print("\n===== HYBRID =====\n")

    acc, std, cost, tcost, lat = multi_seed(seeds, "hybrid", 0.5)

    print(
        f"{'ROUTER (OURS)':12} | "
        f"{acc:.3f} ± {std:.3f} | "
        f"cost={cost:.3f} | "
        f"token={tcost:.3f} | "
        f"lat={lat:.3f}s"
    )