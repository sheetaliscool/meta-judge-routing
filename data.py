import random
from datasets import load_dataset


def format_sample(q, a, ctx_list):
    return {
        "question": q,
        "answer": a,
        "context": ctx_list
    }


def load_hotpot(max_samples=1000):
    ds = load_dataset("hotpot_qa", "fullwiki", split="train")

    data = []
    for item in ds.select(range(max_samples)):
        ctx = []
        for s_list in item["context"]["sentences"]:
            ctx.extend(s_list)

        data.append(format_sample(
            item["question"],
            item["answer"],
            ctx
        ))

    return data


def load_squad(max_samples=1000):
    ds = load_dataset("squad_v2", split="train")

    data = []
    for item in ds.select(range(max_samples)):
        if len(item["answers"]["text"]) == 0:
            a = "unanswerable"
        else:
            a = item["answers"]["text"][0]

        data.append(format_sample(
            item["question"],
            a,
            [item["context"]]
        ))
        

    return data


def prepare_data(seed=42):
    random.seed(seed)

    data = load_hotpot() + load_squad()
    random.shuffle(data)

    n = len(data)

    train = data[:int(0.6*n)]
    val   = data[int(0.6*n):int(0.8*n)]
    test  = data[int(0.8*n):]

    corpus = []
    for item in train:
        corpus.extend(item["context"])

    return train, val, test, corpus