import json
import csv
import re

from data import prepare_data
from rag import Retriever, Generator, RAG
from judges import LLMJudge, NLIJudge, Router
from cache_utils import load_cache
from metrics import f1_score

# =====================================================
# TEXT NORMALIZATION
# =====================================================
def normalize(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text

def clean_correct(gen, gt):
    g = normalize(gen)
    t = normalize(gt)

    if g == t:
        return 1

    if g in t or t in g:
        if len(g) > 2 and len(t) > 2:
            return 1

    score = f1_score(g, t)
    return int(score >= 0.60)

# =====================================================
# LOAD DATA
# =====================================================
train, val, test, corpus = prepare_data(42)

retriever = Retriever()
retriever.build_index(corpus)

rag = RAG(retriever, Generator())
slm = NLIJudge()
llm = LLMJudge("llm_cache.json")

rag_cache = load_cache("rag_cache.json")
slm_cache = load_cache("slm_cache.json")

# =====================================================
# LOAD BEST LAMBDA
# =====================================================
with open("full_results.json", "r") as f:
    results = json.load(f)

best_lambda = 0.20
for r in results:
    if r["method"] == "best_final":
        best_lambda = r["lambda"]
        break

print(f"\nUsing lambda = {best_lambda}")

# =====================================================
# TRAIN ROUTER
# =====================================================
router = Router()
router.fit(train, rag, slm, llm, rag_cache, slm_cache)

# =====================================================
# STORAGE
# =====================================================
easy_accept = None
easy_reject = None
router_rescue = []

# =====================================================
# SEARCH ENTIRE TEST SET
# =====================================================
for item in test:

    q = item["question"]
    gt = item["answer"]

    out = rag.forward(q)
    gen = out["ans"]

    gt_label = clean_correct(gen, gt)

    entail, unc = slm.score_batch([q], [out["ctx"]], [gen])
    entail = float(entail[0])
    unc = float(unc[0])

    slm_pred = int((entail > 0.4) and (unc < 0.35))
    llm_pred = llm.judge_cached(q, out["ctx"], gen)

    feat = router.feat(out["sims"], out["ans_len"], entail, unc)
    use_llm = router.route(feat, best_lambda)

    final_pred = llm_pred if use_llm else slm_pred

    row = {
        "Question": q,
        "Generated Answer": gen,
        "Ground Truth": gt,
        "SLM": slm_pred,
        "LLM": llm_pred,
        "Router Used LLM": int(use_llm),
        "Final": final_pred
    }

    # -------------------------------------------------
    # EASY ACCEPT
    # correct answer, both judges accept
    # -------------------------------------------------
    if (
        easy_accept is None and
        gt_label == 1 and
        slm_pred == 1 and
        llm_pred == 1 and
        final_pred == 1
    ):
        row["Case Type"] = "Easy Accept"
        easy_accept = row
        continue

    # -------------------------------------------------
    # EASY REJECT
    # wrong answer, both reject
    # -------------------------------------------------
    if (
        easy_reject is None and
        gt_label == 0 and
        slm_pred == 0 and
        llm_pred == 0 and
        final_pred == 0
    ):
        row["Case Type"] = "Easy Reject"
        easy_reject = row
        continue

    # -------------------------------------------------
    # ROUTER RESCUE
    # SLM wrong, LLM right, router escalates
    # -------------------------------------------------
    if (
        len(router_rescue) < 2 and
        slm_pred != gt_label and
        llm_pred == gt_label and
        use_llm and
        final_pred == gt_label
    ):
        row["Case Type"] = "Router Rescue"
        router_rescue.append(row)
        continue

# =====================================================
# FINAL ROWS
# =====================================================
final_rows = []

if easy_accept is not None:
    final_rows.append(easy_accept)

if easy_reject is not None:
    final_rows.append(easy_reject)

final_rows.extend(router_rescue)

# =====================================================
# SAVE CSV
# =====================================================
with open("paper_final_cases.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Case Type",
            "Question",
            "Generated Answer",
            "Ground Truth",
            "SLM",
            "LLM",
            "Router Used LLM",
            "Final"
        ]
    )
    writer.writeheader()
    writer.writerows(final_rows)

print("Saved: paper_final_cases.csv")

# =====================================================
# PRINT
# =====================================================
print("\n================ FINAL PAPER CASES ================\n")

for r in final_rows:
    print("Case Type :", r["Case Type"])
    print("Q         :", r["Question"])
    print("Generated :", r["Generated Answer"])
    print("GT        :", r["Ground Truth"])
    print("SLM / LLM :", r["SLM"], "/", r["LLM"])
    print("Used LLM  :", r["Router Used LLM"])
    print("Final     :", r["Final"])
    print("-" * 75)

# =====================================================
# STATUS
# =====================================================
if easy_accept is None:
    print("\nNo clean Easy Accept found in full test set.")