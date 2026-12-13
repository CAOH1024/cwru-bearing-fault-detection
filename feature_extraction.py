# 从每个原始波形窗口提取八项时域统计特征。

import numpy as np
from scipy.stats import kurtosis, skew


FEATURE_NAMES = ("rms", "ptp", "kurtosis", "std", "skew", "peak", "crest", "mav")


def extract_features(waveforms):
    # 输入每行是一个窗口。axis=1 表示沿时间轴计算，平方、求均值、开方后得到该窗的均方根。
    rms = np.sqrt(np.mean(waveforms ** 2, axis=1))
    absolute = np.abs(waveforms)
    # 先取绝对值再取最大值，使正、负方向的振动峰值都能参与比较。
    peak = absolute.max(axis=1)
    # 每项特征产生一列，按 FEATURE_NAMES 的顺序拼成 (窗口数, 8) 的逻辑回归输入。
    features = np.column_stack((
        rms,                                           # 均方根
        np.ptp(waveforms, axis=1),                     # 峰峰值
        # 峭度对尖峰敏感；偏度衡量振幅分布向正值或负值一侧偏斜的程度。
        kurtosis(waveforms, axis=1, fisher=False),     # Pearson 峭度，正态分布为 3
        waveforms.std(axis=1),                         # 标准差
        skew(waveforms, axis=1),                       # 偏度
        peak,                                          # 绝对峰值
        # 用峰值与均方根之比衡量峰值的突出程度，分母设置下限以避免除零。
        peak / np.maximum(rms, 1e-12),                 # 峰值因子，保护分母
        absolute.mean(axis=1),                         # 平均绝对值
    ))
    return features
