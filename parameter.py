# 第一层使用奇数长度卷积核，左右各补 kernel // 2 个点，保证输出长度相同。
KERNELS = [3, 7, 15, 31, 63]
THRESHOLDS = [0.1, 0.3, 0.5, 0.7, 0.9]


def kernel_groups():
    # 长度 15 已经在消融实验的完整模型中训练过。
    return {f"卷积核{k}": {"kernel": k} for k in KERNELS if k != 15}

# 对同一个模型的输出改变判定阈值，避免把重新训练带来的随机差异混入结果。
def threshold_groups(val_y, scores, best):
    import numpy as np

    groups = {str(t): t for t in THRESHOLDS}
    groups["验证集最大F1"] = best
    # 在验证集上找两个接近分类边界的阈值，分别观察误报与漏检。
    # 取正常分数的第 95 百分位和故障分数的第 5 百分位，各种子分别计算。
    groups["正常P95"] = np.quantile(scores[val_y == 0], 0.95)
    groups["故障P05"] = np.quantile(scores[val_y == 1], 0.05)
    return groups
