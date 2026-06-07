from collections import Counter


def normalize(text):
    return text.lower().strip()


# -------------------------
# TASK METRICS
# -------------------------

def f1_score(pred, gt):
    pred_tokens = normalize(pred).split()
    gt_tokens = normalize(gt).split()

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    p = num_same / len(pred_tokens)
    r = num_same / len(gt_tokens)

    return 2 * p * r / (p + r)


def exact_match(pred, gt):
    return int(normalize(pred) == normalize(gt))