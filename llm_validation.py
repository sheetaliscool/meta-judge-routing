import json
import requests
import numpy as np
from data import prepare_data
from rag import Retriever, Generator, RAG
from metrics import f1_score

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"

# -------------------------
# REAL LLM (MISTRAL)
# -------------------------
def call_mistral(q, ctx, ans):
    prompt = f"""
You are an evaluator.

Question: {q}
Context: {" ".join(ctx[:3])[:500]}
Answer: {ans}

Is the answer correct? Reply ONLY with YES or NO.
"""

    try:
        res = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=30
        )

        out = res.json()["response"].strip().lower()

        if "yes" in out:
            return 1
        elif "no" in out:
            return 0
        else:
            return 0

    except Exception as e:
        print("LLM error:", e)
        return 0


# -------------------------
# PROXY LLM (YOUR CURRENT)
# -------------------------
def proxy_llm(ans, ctx):
    return int(f1_score(ans, " ".join(ctx)) > 0.5)


# -------------------------
# MAIN VALIDATION
# -------------------------
def validate(num_samples=100, seed=42):

    print(f"\n🚀 Running LLM validation on {num_samples} samples\n")

    train, val, test, corpus = prepare_data(seed)

    retriever = Retriever()
    retriever.build_index(corpus)

    rag = RAG(retriever, Generator())

    data = test[:num_samples]

    proxy_preds = []
    real_preds = []
    gt_labels = []

    for i, item in enumerate(data):

        q = item["question"]
        gt = item["answer"]

        out = rag.forward(q)

        proxy = proxy_llm(out["ans"], out["ctx"])
        real = call_mistral(q, out["ctx"], out["ans"])

        gt_label = int(f1_score(out["ans"], gt) > 0.5)

        proxy_preds.append(proxy)
        real_preds.append(real)
        gt_labels.append(gt_label)

        if (i+1) % 10 == 0:
            print(f"{i+1}/{num_samples} done")

    proxy_preds = np.array(proxy_preds)
    real_preds = np.array(real_preds)
    gt_labels = np.array(gt_labels)

    # -------------------------
    # METRICS
    # -------------------------
    agreement = np.mean(proxy_preds == real_preds)

    proxy_acc = np.mean(proxy_preds == gt_labels)
    real_acc = np.mean(real_preds == gt_labels)

    # -------------------------
    # PRINT TABLE
    # -------------------------
    print("\n===== VALIDATION RESULTS =====\n")

    print(f"Agreement (Proxy vs Mistral): {agreement:.3f}")
    print(f"Proxy Accuracy: {proxy_acc:.3f}")
    print(f"Mistral Accuracy: {real_acc:.3f}")

    # -------------------------
    # SAVE JSON (for paper)
    # -------------------------
    result = {
        "samples": num_samples,
        "agreement": float(agreement),
        "proxy_accuracy": float(proxy_acc),
        "mistral_accuracy": float(real_acc)
    }

    json.dump(result, open("llm_validation.json", "w"), indent=2)

    print("\nSaved to llm_validation.json\n")


if __name__ == "__main__":
    validate(num_samples=100)