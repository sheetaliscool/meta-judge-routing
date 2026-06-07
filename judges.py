import torch
import numpy as np
import json
import os
import requests
import hashlib

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.ensemble import RandomForestClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"


# -------------------------
# KEY UTILITY
# -------------------------
def make_key(*args):
    text = "||".join(args)
    return hashlib.md5(text.encode()).hexdigest()


# -------------------------
# LLM JUDGE
# -------------------------
class LLMJudge:
    def __init__(self, cache_path="llm_cache.json"):
        self.cache_path = cache_path

        if os.path.exists(cache_path):
            with open(cache_path) as f:
                self.cache = json.load(f)
        else:
            self.cache = {}

    def save(self):
        with open(self.cache_path, "w") as f:
            json.dump(self.cache, f, indent=2)

    def judge_cached(self, q, ctx, ans):

        ctx_str = " ".join(ctx[:3])[:500]
        key = make_key(q, ans, ctx_str)

        if key in self.cache:
            return self.cache[key]

        prompt = f"""
You are an evaluator.

Question: {q}
Context: {ctx_str}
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

            if out.startswith("yes"):
                pred = 1
            elif out.startswith("no"):
                pred = 0
            else:
                pred = 0

        except Exception:
            pred = 0

        self.cache[key] = pred
        return pred


# -------------------------
# NLI JUDGE (SLM)
# -------------------------
class NLIJudge:
    def __init__(self):
        name = "MoritzLaurer/deberta-v3-base-mnli-fever-anli"

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)

        self.model.to(DEVICE)
        self.model.eval()

        if DEVICE == "cuda":
            self.model = self.model.half()

    def _build_inputs(self, questions, ctxs, answers):
        premises = [" ".join(c[:3])[:500] for c in ctxs]
        hypos = [f"The answer to '{q}' is '{a}'" for q, a in zip(questions, answers)]

        inp = self.tok(
            premises,
            hypos,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        return {k: v.to(DEVICE) for k, v in inp.items()}

    def score_batch(self, questions, ctxs, answers):

        inp = self._build_inputs(questions, ctxs, answers)

        with torch.no_grad():
            logits = self.model(**inp).logits

        probs = torch.softmax(logits, dim=-1)

        entail = probs[:, 2].cpu().numpy()
        unc = 1 - probs.max(dim=1).values.cpu().numpy()

        return entail, unc


# -------------------------
# ROUTER
# -------------------------
class Router:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=42
        )

    # -------------------------
    # FEATURES
    # -------------------------
    def feat(self, sims, ans_len, entail, uncertainty):
        return np.array([
            entail,
            uncertainty,
            abs(entail - 0.5),
            ans_len
        ])

    # -------------------------
    # ROUTER TRAINING
    # -------------------------
    def fit(self, data, rag, slm, llm, rag_cache, slm_cache):

        X, y = [], []

        batch_q, batch_ctx, batch_ans, batch_meta = [], [], [], []
        BATCH_SIZE = 16

        for item in data:
            q, gt = item["question"], item["answer"]
            q_key = make_key(q)

            # -------------------------
            # RAG CACHE
            # -------------------------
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

            batch_q.append(q)
            batch_ctx.append(out["ctx"])
            batch_ans.append(out["ans"])
            batch_meta.append((q, gt, out))

            if len(batch_q) >= BATCH_SIZE:

                entail_batch, unc_batch = slm.score_batch(batch_q, batch_ctx, batch_ans)

                for (q, gt, out), entail, unc in zip(batch_meta, entail_batch, unc_batch):

                    slm_key = make_key(q, out["ans"])
                    slm_cache[slm_key] = {"entail": float(entail), "unc": float(unc)}

                    # -------------------------
                    # CORRECTNESS SIGNALS
                    # -------------------------
                    from metrics import f1_score

                    slm_pred = int((entail > 0.5) and (unc < 0.4))
                    llm_pred = llm.judge_cached(q, out["ctx"], out["ans"])

                    gt_label = int(f1_score(out["ans"], gt) > 0.3)

                    slm_correct = int(slm_pred == gt_label)
                    llm_correct = int(llm_pred == gt_label)

                    # Only escalate if LLM is useful
                    target = int((llm_correct == 1) and (slm_correct == 0))

                    X.append(self.feat(out["sims"], out["ans_len"], entail, unc))
                    y.append(target)

                batch_q, batch_ctx, batch_ans, batch_meta = [], [], [], []

        # -------------------------
        # TRAIN MODEL
        # -------------------------
        self.model.fit(X, y)

    # -------------------------
    # ROUTING (COST-AWARE)
    # -------------------------
    def route(self, feat, lam):

        proba = self.model.predict_proba([feat])[0]

        # probability LLM is needed
        err = proba[1] if len(proba) > 1 else 0.0

        cost_penalty = 0.25

        return err > (lam + cost_penalty)