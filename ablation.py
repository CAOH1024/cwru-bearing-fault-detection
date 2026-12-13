# 每组只修改基准模型的一项设置。空字典表示采用 cnn1d.py 中的默认值。
import torch

from cnn1d import CPU_THREADS, train_cnn, predict_scores, waveform_tensor
from data_processing import read_split
from validation import choose_threshold

ABLATIONS = {
    "完整模型": {},
    "去除 BN": {"use_bn": False},
    "去除 Dropout": {"dropout": 0.0},
    "去除第三组卷积": {"third": False},
    "去除输入标准化": {"normalize": False},
}


def train_groups(seed, groups):
    # 各组使用完全相同的训练窗口和验证窗口。每组训练前重新设置同一个种子。
    torch.set_num_threads(CPU_THREADS)
    x, y = read_split([0, 1])
    vx, vy = read_split([2])
    fitted = {}
    for name, settings in groups.items():
        print(name, seed, flush=True)
        options = settings.copy()
        # 均值取 0、标准差取 1 等价于直接输入原始波形。
        mean, std = (x.mean(), x.std()) if options.pop("normalize", True) else (0, 1)
        train = waveform_tensor(x, mean, std)
        val = waveform_tensor(vx, mean, std)
        model = train_cnn(train, y, val, vy, seed, **options)
        scores = predict_scores(model, val)
        threshold = choose_threshold(vy, scores)
        fitted[name] = (model, mean, std, scores, threshold)
    return fitted

# 组别对应 3 马力文件编号。外圈故障的测点方向为 6 点钟方向。
TEST_FILES = {
    100: ("正常", 0), 112: ("内圈", 0.007), 125: ("滚动体", 0.007),
    138: ("外圈", 0.007), 177: ("内圈", 0.014), 192: ("滚动体", 0.014),
    204: ("外圈", 0.014),
}


def evaluate_groups(fitted, output):
    import csv
    import numpy as np
    from parameter import KERNELS, threshold_groups
    from validation import classification_metrics, confusion_counts

    # 在读取测试集前，确定各个种子要比较的阈值。
    _, val_y = read_split([2])
    thresholds = {}
    for seed, models in fitted.items():
        _, _, _, scores, best = models["完整模型"]
        thresholds[seed] = threshold_groups(val_y, scores, best)

    test_x, test_y, files = read_split([3], with_groups=True)
    tables = {"消融实验": [], "卷积核实验": [], "阈值实验": []}
    by_file = []
    for seed, models in fitted.items():
        # 每个模型在测试集上只推理一次。三个实验共用完整模型的分数。
        predictions = {}
        for name, (model, mean, std, val_scores, best) in models.items():
            test_wave = waveform_tensor(test_x, mean, std)
            predictions[name] = (val_scores, predict_scores(model, test_wave))

        # 每一项依次给出实验名、表中展示的组别、调用的模型和判定阈值。
        cases = []
        for name in ABLATIONS:
            cases.append(("消融实验", name, name, models[name][-1]))
        for k in KERNELS:
            name = "完整模型" if k == 15 else f"卷积核{k}"
            cases.append(("卷积核实验", str(k), name, models[name][-1]))
        for rule, threshold in thresholds[seed].items():
            cases.append(("阈值实验", rule, "完整模型", threshold))

        for study, group, name, threshold in cases:
            val_scores, test_scores = predictions[name]
            for hp, y, scores in [(2, val_y, val_scores), (3, test_y, test_scores)]:
                metrics = classification_metrics(y, scores, threshold)
                counts = confusion_counts(y, scores, threshold)
                tables[study].append([group, seed, hp, threshold, *metrics.values(), *counts])

            # 同一个文件中的窗口只有一种真实类别。正常组统计误报，故障组统计漏检。
            for number, (part, diameter) in TEST_FILES.items():
                mask = files == number
                _, _, fp, fn = confusion_counts(test_y[mask], test_scores[mask], threshold)
                by_file.append([study, group, seed, f"{number}.mat", part, diameter, mask.sum(), fp, fn])

    output.mkdir(exist_ok=True)
    header = ["组别", "随机种子", "马力", "判定阈值", "准确率", "精确率", "F1", "误报率", "漏检率",
              "真正TP", "真负TN", "误报FP", "漏检FN"]
    for study, rows in tables.items():
        with (output / f"{study}.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
            # 先按种子列出原始结果，再对同组同负载的指标求均值与样本标准差。
            for group in dict.fromkeys(row[0] for row in rows):
                for hp in (2, 3):
                    values = [r[4:] for r in rows if r[0] == group and r[2] == hp]
                    writer.writerow([group, "均值", hp, "", *np.mean(values, axis=0)])
                    if len(values) > 1:
                        writer.writerow([group, "标准差", hp, "", *np.std(values, axis=0, ddof=1)])

    with (output / "测试集分组.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["实验", "组别", "随机种子", "文件", "部位", "直径（英寸）", "窗口数", "误报数", "漏检数"])
        writer.writerows(by_file)
