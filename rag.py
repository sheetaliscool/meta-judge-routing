import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------
# RETRIEVER
# -------------------------
class Retriever:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)

    def build_index(self, corpus):
        self.corpus = corpus
        self.emb = self.model.encode(
            corpus,
            normalize_embeddings=True,
            batch_size=128
        )

    def retrieve(self, query, k=5):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = np.dot(self.emb, q)

        idx = np.argsort(sims)[-k:][::-1]
        docs = [self.corpus[i] for i in idx]

        return docs, sims[idx]

    # Batch retrieval
    def retrieve_batch(self, queries, k=5):
        q_emb = self.model.encode(
            queries,
            normalize_embeddings=True,
            batch_size=64
        )

        all_ctx = []
        all_sims = []

        for q in q_emb:
            sims = np.dot(self.emb, q)
            idx = np.argsort(sims)[-k:][::-1]

            docs = [self.corpus[i] for i in idx]
            all_ctx.append(docs)
            all_sims.append(sims[idx])

        return all_ctx, all_sims


# -------------------------
# GENERATOR
# -------------------------
class Generator:
    def __init__(self):
        self.pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            device=0 if DEVICE == "cuda" else -1
        )

    def _build_prompt(self, q, ctx):
        context_str = " ".join(ctx[:5])[:500]

        return f"""
Answer the question using ONLY the given context.
Give a short, precise answer.

Question: {q}
Context: {context_str}

Answer:
"""

    def generate(self, q, ctx):
        prompt = self._build_prompt(q, ctx)

        output = self.pipe(prompt, max_new_tokens=32)

        if isinstance(output, list) and len(output) > 0:
            text = output[0].get("generated_text", "")
        else:
            text = str(output)

        if prompt in text:
            text = text.replace(prompt, "")

        return text.strip()

    # Batch generation
    def generate_batch(self, questions, contexts, batch_size=8):
        prompts = [self._build_prompt(q, ctx) for q, ctx in zip(questions, contexts)]

        outputs = self.pipe(
            prompts,
            max_new_tokens=32,
            batch_size=batch_size
        )

        results = []

        for prompt, out in zip(prompts, outputs):
            text = out.get("generated_text", "")

            if prompt in text:
                text = text.replace(prompt, "")

            results.append(text.strip())

        return results


# -------------------------
# RAG
# -------------------------
class RAG:
    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator

    def forward(self, q):
        ctx, sims = self.retriever.retrieve(q)
        ans = self.generator.generate(q, ctx)

        return {
            "ctx": ctx,
            "sims": sims,
            "ans": ans,
            "ans_len": len(ans)
        }

    # Batch forward
    def forward_batch(self, questions, k=5):
        ctxs, sims_list = self.retriever.retrieve_batch(questions, k=k)

        answers = self.generator.generate_batch(questions, ctxs)

        outputs = []

        for ctx, sims, ans in zip(ctxs, sims_list, answers):
            outputs.append({
                "ctx": ctx,
                "sims": sims,
                "ans": ans,
                "ans_len": len(ans),
                # Precompute context string for LLM evaluation
                "ctx_str": " ".join(ctx[:3])[:500]
            })

        return outputs