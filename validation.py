import numpy as np


def confusion_counts(labels, scores, threshold):
    # 分数达到阈值时判故障，统计四种判定的窗口数。
    actual = np.asarray(labels) == 1
    predicted = np.asarray(scores) >= threshold
    # 布尔数组中 & 表示同时满足两个条件，~ 表示取反。TP 是实际故障且判为故障的窗口数。
    tp = int(np.count_nonzero(actual & predicted))
    # TN 为正常判正常，FP 为正常判故障（误报），FN 为故障判正常（漏检）。
    tn = int(np.count_nonzero(~actual & ~predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    fn = int(np.count_nonzero(actual & ~predicted))
    return tp, tn, fp, fn


def classification_metrics(labels, scores, threshold):
    tp, tn, fp, fn = confusion_counts(labels, scores, threshold)
    return {
        # ACC 统计全部窗口中的正确比例，Precision 统计预测故障的窗口中有多少确实故障。
        "acc": (tp + tn) / max(1, tp + tn + fp + fn),
        "precision": tp / max(1, tp + fp),
        # F1 是精确率和召回率的调和平均。这里使用计数的等价公式，分母为零时返回 0。
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        # 误报率以实际正常窗口为分母，漏检率以实际故障窗口为分母。
        "fpr": fp / max(1, fp + tn),
        "fnr": fn / max(1, fn + tp),
    }


def choose_threshold(val_labels, val_scores):
    # 只看 2 HP 验证分数，按 F1 最大、误报最少、漏检最少、阈值最高选取。
    # 同一对相邻分数之间，判定结果相同。额外加入全报和全判正常的边界。
    scores = np.asarray(val_scores, dtype=float)
    # 阈值取 0 时全部判故障；nextafter 给出略大于最高分的阈值，使全部窗口判正常。
    candidates = np.unique(np.r_[scores, 0.0, np.nextafter(scores.max(), np.inf)])
    def rank(threshold):
        metrics = classification_metrics(val_labels, scores, threshold)
        # 元组从左到右比较，先取 F1 较高的阈值。错误率前加负号，使并列时较低的错误率优先。
        return metrics["f1"], -metrics["fpr"], -metrics["fnr"], threshold

    return max(candidates, key=rank)

