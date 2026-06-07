import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import torch


# =====================================================
# RETRIEVER
# =====================================================
class Retriever:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.corpus = None
        self.embeddings = None

    def build_index(self, corpus):
        self.corpus = corpus
        self.embeddings = self.model.encode(
            corpus,
            normalize_embeddings=True,
            show_progress_bar=True
        )

    def retrieve(self, query, k=5):
        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        sims = np.dot(self.embeddings, q_emb)

        idx = np.argsort(sims)[-k:][::-1]
        docs = [self.corpus[i] for i in idx]

        return docs, sims[idx]


# =====================================================
# GENERATOR
# =====================================================
class Generator:
    def __init__(self, model_name="google/flan-t5-large"):
        self.device = 0 if self._has_gpu() else -1

        self.pipe = pipeline(
            "text2text-generation",
            model=model_name,
            device=self.device
        )

    def _has_gpu(self):
        try:
            return torch.cuda.is_available()
        except:
            return False

    def generate(self, question, contexts):
        context_str = " ".join(contexts[:5])[:1000]

        prompt = f"""
Answer briefly and factually.

Question: {question}
Context: {context_str}

Answer:
"""

        output = self.pipe(
            prompt,
            max_new_tokens=32,
            do_sample=False
        )[0]["generated_text"]

        return output.strip()


# =====================================================
# RAG PIPELINE
# =====================================================
class RAGPipeline:
    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator

    def answer(self, question, return_debug=False):
        """
        Full RAG step:
        1. Retrieve documents
        2. Generate answer
        """

        contexts, sims = self.retriever.retrieve(question)
        answer = self.generator.generate(question, contexts)

        if return_debug:
            return {
                "question": question,
                "contexts": contexts,
                "similarities": sims,
                "answer": answer
            }

        return answer

    def batch_answer(self, questions):
        outputs = []
        for q in questions:
            outputs.append(self.answer(q))
        return outputs


# =====================================================
# EXTENDED RAG (FOR RESEARCH FEATURES)
# =====================================================
class RAGWithFeatures(RAGPipeline):
    """
    Extends RAG to expose features for router / analysis
    """

    def forward(self, question):
        contexts, sims = self.retriever.retrieve(question)
        answer = self.generator.generate(question, contexts)

        features = {
            "contexts": contexts,
            "sims": sims,
            "answer": answer,
            "answer_length": len(answer),
            "sim_mean": float(np.mean(sims)),
            "sim_std": float(np.std(sims)),
            "sim_max": float(np.max(sims))
        }

        return features


# =====================================================
# OPTIONAL: RETRIEVER VARIANTS (ABLATION READY)
# =====================================================
class RandomRetriever(Retriever):
    def retrieve(self, query, k=5):
        idx = np.random.choice(len(self.corpus), k, replace=False)
        docs = [self.corpus[i] for i in idx]
        sims = np.zeros(k)
        return docs, sims


# =====================================================
# OPTIONAL: GENERATOR VARIANTS
# =====================================================
class DummyGenerator:
    def generate(self, question, contexts):
        return contexts[0] if contexts else "unknown"