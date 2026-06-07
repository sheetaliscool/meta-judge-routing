import numpy as np
from math import comb

def mcnemar_test(pred_a, pred_b, gt):
    a_correct = (pred_a == gt)
    b_correct = (pred_b == gt)

    n01 = np.sum((a_correct == 0) & (b_correct == 1))
    n10 = np.sum((a_correct == 1) & (b_correct == 0))

    stat = (abs(n01 - n10) - 1)**2 / (n01 + n10 + 1e-8)

    n = n01 + n10
    k = min(n01, n10)

    p = sum(comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return stat, min(2*p, 1.0)


def paired_bootstrap(pred_a, pred_b, gt, n_samples=5000):
    N = len(gt)
    diffs = []

    for _ in range(n_samples):
        idx = np.random.randint(0, N, N)
        acc_a = np.mean(pred_a[idx] == gt[idx])
        acc_b = np.mean(pred_b[idx] == gt[idx])
        diffs.append(acc_a - acc_b)

    diffs = np.array(diffs)

    return (
        np.mean(diffs),
        (np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)),
        min(2 * np.mean(diffs <= 0), 1.0)
    )