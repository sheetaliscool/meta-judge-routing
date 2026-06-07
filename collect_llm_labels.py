import time
from data import prepare_data
from rag import Retriever, Generator, RAG
from judges import LLMJudge

print("\n🚀 Collecting LLM labels (FAST MODE)\n")

train, val, test, corpus = prepare_data()

retriever = Retriever()
retriever.build_index(corpus)

rag = RAG(retriever, Generator())

# Use same cache
llm = LLMJudge("llm_cache.json")

MAX_CALLS = 2500

rag_cache = {}

start = time.time()
count = 0

dataset = train + val

for i, item in enumerate(dataset):

    if count >= MAX_CALLS:
        break

    q = item["question"]

    if q not in rag_cache:
        rag_cache[q] = rag.forward(q)

    out = rag_cache[q]

    ctx_short = [" ".join(out["ctx"][:2])[:300]]

    llm.judge_cached(q, ctx_short, out["ans"])

    count += 1

    if count % 2 == 0:
        elapsed = time.time() - start
        avg = elapsed / count
        remaining = avg * (MAX_CALLS - count)

        print(f"✅ {count}/{MAX_CALLS} done | "
              f"{elapsed:.1f}s elapsed | "
              f"~{remaining:.1f}s remaining")

# Save cache
llm.save()

print("\n✅ Done!")
print(f"Total time: {time.time() - start:.2f}s")
print("Saved to llm_cache.json\n")