# =========================
# ROUTING BEHAVIOR PLOT
# =========================

from data import prepare_data
from rag import Retriever, Generator, RAG
from judges import LLMJudge, NLIJudge, Router
from cache_utils import load_cache

import matplotlib.pyplot as plt
import numpy as np
import json
import pandas as pd

print("\nGenerating routing behavior plot...\n")

# -------------------------
# LOAD DATA + PIPELINE
# -------------------------
train, val, test, corpus = prepare_data(42)

retriever = Retriever()
retriever.build_index(corpus)

rag = RAG(retriever, Generator())

slm = NLIJudge()
llm = LLMJudge("llm_cache.json")

rag_cache = load_cache("rag_cache.json")
slm_cache = load_cache("slm_cache.json")

# -------------------------
# LOAD BEST λ
# -------------------------
with open("full_results.json", "r") as f:
    results = json.load(f)

df = pd.DataFrame(results)
best_row = df[df["method"] == "best_final"].iloc[0]
best_lambda = best_row["lambda"]

# -------------------------
# TRAIN ROUTER
# -------------------------
router = Router()
router.fit(train, rag, slm, llm, rag_cache, slm_cache)

# -------------------------
# COLLECT DATA
# -------------------------
entails = []
uncerts = []
routes = []

for item in test:

    q = item["question"]
    out = rag.forward(q)

    # SLM scores
    entail, unc = slm.score_batch([q], [out["ctx"]], [out["ans"]])
    entail, unc = entail[0], unc[0]

    # router decision
    feat = router.feat(out["sims"], out["ans_len"], entail, unc)
    use_llm = router.route(feat, best_lambda)

    entails.append(entail)
    uncerts.append(unc)
    routes.append(int(use_llm))

entails = np.array(entails)
uncerts = np.array(uncerts)
routes = np.array(routes)

# -------------------------
# Add small jitter for visualization clarity
# -------------------------
np.random.seed(42)
entails_jitter = entails + np.random.normal(0, 0.005, size=len(entails))
uncerts_jitter = uncerts + np.random.normal(0, 0.005, size=len(uncerts))

# -------------------------
# PLOT
# -------------------------
plt.figure(figsize=(6,5))

# SLM points
plt.scatter(
    entails_jitter[routes == 0],
    uncerts_jitter[routes == 0],
    label="SLM (Low-cost verification)",
    alpha=0.7,
    s=25
)

# LLM points
plt.scatter(
    entails_jitter[routes == 1],
    uncerts_jitter[routes == 1],
    label="LLM (High-cost verification)",
    alpha=0.8,
    s=30
)

# -------------------------
# APPROXIMATE DECISION BOUNDARY (visual aid)
# -------------------------
# NOTE: Router is non-linear → we approximate for visualization
threshold = np.percentile(entails, 60)

plt.axvline(
    x=threshold,
    linestyle='--',
    linewidth=1
)

# -------------------------
# LABELS + TITLE
# -------------------------
plt.xlabel("Entailment Score")
plt.ylabel("Uncertainty")

plt.title("Routing Decisions Based on Entailment and Uncertainty")

# -------------------------
# ANNOTATION (KEY INSIGHT)
# -------------------------
plt.text(
    0.65,
    0.45,
    "High uncertainty → LLM",
    fontsize=9
)

# -------------------------
# LEGEND + STYLE
# -------------------------
plt.legend(frameon=True)
plt.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig("fig_routing_behavior.png", dpi=300)
plt.close()

print("✅ Saved: fig_routing_behavior.png (final version)")