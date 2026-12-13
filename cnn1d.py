# 定义、训练和使用一维 CNN 波形基线。

from copy import deepcopy

import numpy as np
import torch
from torch import nn


MAX_EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 5
CPU_THREADS = 3


class BearingCNN(nn.Module):
    # 输入形状为 (批大小, 1, 4096)，每个窗口输出一个故障 logit。

    def __init__(self, kernel=15, use_bn=True, dropout=0.3, third=True):
        super().__init__()

        # 输入为单通道波形。卷积核默认每次看 15 个采样点，步长为 2，时间长度由 4096 变为 2048。
        self.conv1 = nn.Conv1d(1, 16, kernel_size=kernel, stride=2, padding=kernel // 2)
        # 按通道进行批归一化，再经 ReLU 激活和最大池化。第一次池化每 4 个位置取最大值。
        self.bn1 = nn.BatchNorm1d(16) if use_bn else nn.Identity()
        self.pool1 = nn.MaxPool1d(4)

        # 第二层把 16 个通道组合为 32 个通道。两端各补 3 点，卷积保持长度 512。
        self.conv2 = nn.Conv1d(16, 32, kernel_size=7, stride=1, padding=3)
        self.bn2 = nn.BatchNorm1d(32) if use_bn else nn.Identity()
        self.pool2 = nn.MaxPool1d(4)

        # 第三层输出 64 个通道。卷积保持长度 128，随后每两个位置取一次最大值。
        self.third = third
        if third:
            self.conv3 = nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2)
            self.bn3 = nn.BatchNorm1d(64) if use_bn else nn.Identity()
            self.pool3 = nn.MaxPool1d(2)

        self.relu = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        # 全局池化后每个通道剩一个均值。训练时随机将部分特征置零，最后用全连接层计算故障分数。
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(64 if third else 32, 1)

    # 调用 model(x) 时执行以下运算。形状按“批大小、通道数、时间长度”排列。
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)  # (批大小, 16, 512)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)  # (批大小, 32, 128)

        # 去掉第三组时，直接汇总第二组的 32 个通道。
        if self.third:
            x = self.conv3(x)
            x = self.bn3(x)
            x = self.relu(x)
            x = self.pool3(x)  # (批大小, 64, 64)

        x = self.global_pool(x)  # (批大小, 通道数, 1)
        x = x.flatten(1)         # (批大小, 通道数)
        x = self.dropout(x)
        return self.fc(x)        # (批大小, 1)


def waveform_tensor(waveforms, mean, std):
    # 使用训练集的整体均值、标准差变换波形，并补上 CNN 所需的通道维。
    scaled = ((waveforms - mean) / std).astype(np.float32)
    # 插入单通道维度，将 (窗口数, 4096) 变为 (窗口数, 1, 4096)。
    return torch.from_numpy(scaled).unsqueeze(1)


@torch.no_grad()
def predict_logits(model, signals):
    # 分批计算 (窗口数,) 的 logit，关闭 Dropout 并固定 BN 的统计量。
    model.eval()
    return torch.cat([model(batch).flatten() for batch in signals.split(128)])


def train_cnn(train_x, train_y, val_x, val_y, seed, **options):
    # 仅用训练批次更新参数，返回 2 HP 验证损失最低的模型。
    torch.manual_seed(seed)
    # 单独用这个生成器打乱样本编号，让每个种子的批次顺序可以复现。
    shuffle = torch.Generator().manual_seed(seed)

    model = BearingCNN(**options)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 二元交叉熵损失直接接收网络的原始分数，在内部完成 sigmoid 对应的计算。
    loss_fn = nn.BCEWithLogitsLoss()
    train_labels = torch.as_tensor(train_y, dtype=torch.float32)
    val_labels = torch.as_tensor(val_y, dtype=torch.float32)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        # 每轮先打乱窗口编号，再分批。波形和标签用同一组下标取出。
        for ids in torch.randperm(len(train_x), generator=shuffle).split(BATCH_SIZE):
            # 清除上一批的梯度，随后计算当前损失、反向传播，并用 Adam 更新参数。
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[ids]).flatten(), train_labels[ids])
            loss.backward()
            optimizer.step()

        # 每轮结束后，在验证集上计算平均损失，据此选择这次训练的最佳轮次。
        val_loss = loss_fn(predict_logits(model, val_x), val_labels).item()
        print(f"CNN seed={seed}  epoch={epoch:02d}  val_loss={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            # 复制当前权重和批归一化统计量，使后续训练不会改写这份最佳状态。
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model


def predict_scores(model, signals):
    # 将每个 logit 变为 [0, 1] 的故障分数。
    return predict_logits(model, signals).sigmoid().numpy().astype(float)


