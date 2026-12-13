# 按负载读取驱动端信号，返回波形和二分类标签。
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA_DIR = Path(__file__).parent / "data" / "raw"
WINDOW_SIZE = 4096


def read_split(loads, with_groups=False):
    # loads 指定要读取的负载，例如 [0, 1]。waves 按文件收集窗口矩阵，labels 按窗口收集标签。
    waves = []
    labels = []
    groups = []
    for hp in loads:
        # 0 HP 文件依次为正常、三种小故障、三种大故障。其他负载的编号依次加 1。
        for first in [97, 109, 122, 135, 174, 189, 201]:
            # 例如 0 HP 的正常文件为 97.mat，1 HP 的正常文件为 98.mat。
            number = first + hp
            mat = loadmat(DATA_DIR / f"{number}.mat")

            # 174.mat 内部变量编号是 173。按完整变量名读取，避免选到其他通道。
            channel = 173 if number == 174 else number
            # 03d 将编号补足三位，DE_time 表示驱动端时域信号。flatten 将列向量展开成一维。
            signal = mat[f"X{channel:03d}_DE_time"].flatten()

            # 每个文件单独切窗，舍弃末尾不足一窗的采样点。
            count = len(signal) // WINDOW_SIZE
            # 截取完整窗口覆盖的部分，每 4096 点排成一行，两行之间没有重叠。
            windows = signal[:count * WINDOW_SIZE].reshape(count, WINDOW_SIZE)
            waves.append(windows)

            # 正常组的窗口标为 0，所有故障组的窗口标为 1。每个窗口都对应一个标签。
            label = 0 if first == 97 else 1
            labels.extend([label] * count)
            # 测试时保留每窗的来源，用于按故障部位和直径统计漏检。
            if with_groups:
                groups.extend([number] * count)

    # 沿行方向合并各个文件。两个返回值的形状分别是 (总窗口数, 4096) 和 (总窗口数,)。
    if with_groups:
        return np.concatenate(waves), np.array(labels), np.array(groups)
    return np.concatenate(waves), np.array(labels)

