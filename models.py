from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import os
import json
from openai import OpenAI

# -------------------------
# GENERATOR (UPGRADE OPTIONAL)
# -------------------------
from transformers import pipeline

class Generator:
    def __init__(self):
        self.pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-large",  # upgraded
            device=0 if self._has_gpu() else -1
        )

    def _has_gpu(self):
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    def generate(self, q, ctx):
        context_str = ' '.join(ctx[:5])[:1000]

        prompt = f"""
Answer briefly.

Q: {q}
Context: {context_str}

Answer:
"""
        return self.pipe(prompt, max_new_tokens=32)[0]["generated_text"].strip()


# -------------------------
# LLM JUDGE (Nemotron / OpenRouter)
# -------------------------
class LLMJudge:
    def __init__(self, model="nvidia/nemotron-3-super"):
        self.client = OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1"
        )
        self.model = model
        self.cache = {}

    def judge(self, q, ctx, ans):
        prompt = f"""
Answer ONLY YES or NO.

Question: {q}
Context: {" ".join(ctx[:3])[:1000]}
Answer: {ans}

Is the answer correct?
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        out = response.choices[0].message.content.lower()
        return 1 if "yes" in out else 0

    def judge_cached(self, q, ctx, ans):
        key = str(hash(q + ans))
        if key not in self.cache:
            self.cache[key] = self.judge(q, ctx, ans)
        return self.cache[key]


# -------------------------
# SLM JUDGE (NLI-BASED)
# -------------------------
class NLIJudge:
    def __init__(self, model_name="microsoft/deberta-v3-base-mnli"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

    def score(self, q, ctx, ans):
        premise = " ".join(ctx[:3])[:500]
        hypothesis = f"The answer to the question '{q}' is '{ans}'"

        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = F.softmax(logits, dim=-1)[0]

        contradiction = probs[0].item()
        neutral = probs[1].item()
        entailment = probs[2].item()

        # uncertainty = entropy proxy
        uncertainty = 1 - max(entailment, neutral, contradiction)

        return entailment, uncertainty