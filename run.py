# 对比统计特征逻辑回归与一维 CNN。
import csv
import random
import sys
from pathlib import Path

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cnn1d
from data_processing import read_split
from feature_extraction import extract_features
from validation import choose_threshold, classification_metrics


def run_baseline(seeds):
    # 每一行 x 是一个窗口，同一行 y 是标签。按负载选文件，再从各文件中切窗。
    train_x, train_y = read_split([0, 1])
    val_x, val_y = read_split([2])
    results = []

    # 1. 逻辑回归使用每个窗口的八项统计特征。
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    # 管道先在训练集上按列标准化八项特征，再用标准化后的特征拟合分类器。
    lr.fit(extract_features(train_x), train_y)
    # 每行有两个类别概率，[:, 1] 取故障类概率，供验证集选择阈值。
    scores = lr.predict_proba(extract_features(val_x))[:, 1]
    lr_threshold = choose_threshold(val_y, scores)
    results.append(["逻辑回归", "无", 2, classification_metrics(val_y, scores, lr_threshold)])

    # 2. CNN 直接使用波形。三个数据集统一使用训练集的均值和标准差。
    mean, std = train_x.mean(), train_x.std()
    train_wave = cnn1d.waveform_tensor(train_x, mean, std)
    val_wave = cnn1d.waveform_tensor(val_x, mean, std)
    models = []
    # 每次从头训练一个 CNN，并保存该模型在 2 HP 验证集上选出的阈值。
    for seed in seeds:
        model = cnn1d.train_cnn(train_wave, train_y, val_wave, val_y, seed)
        scores = cnn1d.predict_scores(model, val_wave)
        threshold = choose_threshold(val_y, scores)
        models.append((seed, model, threshold))
        results.append(["CNN", seed, 2, classification_metrics(val_y, scores, threshold)])

    # 3. 固定模型和阈值后，再用 3 HP 测试。
    test_x, test_y = read_split([3])
    scores = lr.predict_proba(extract_features(test_x))[:, 1]
    results.append(["逻辑回归", "无", 3, classification_metrics(test_y, scores, lr_threshold)])

    # 测试波形沿用训练集的均值和标准差，每个模型使用各自的验证阈值。
    test_wave = cnn1d.waveform_tensor(test_x, mean, std)
    for seed, model, threshold in models:
        scores = cnn1d.predict_scores(model, test_wave)
        results.append(["CNN", seed, 3, classification_metrics(test_y, scores, threshold)])

    # 4. 打印结果并保存一张对比表。
    with Path(__file__).with_name("metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        # 前三列标识模型、种子、数据集和负载。五项指标在文件中保存为比例，在终端显示为百分数。
        writer.writerow(["模型", "随机种子", "马力", "准确率（ACC）", "精确率（Precision）", "F1", "误报率（FPR）", "漏检率（FNR）"])
        for name, seed, hp, metrics in results:
            writer.writerow([name, seed, hp, *metrics.values()])
            summary = "  ".join(f"{key.upper()}={value:.3%}" for key, value in metrics.items())
            print(f"{name} {seed} {hp}  {summary}")



# 把绘图放在主程序中。直接读取实验表格，方便调整图形后单独重画。
def plot_results(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#abb7c4", "text.color": "#193047",
        "axes.labelcolor": "#193047", "xtick.color": "#364e63", "ytick.color": "#364e63",
    })
    colors = {"误报率": "#c05a2a", "漏检率": "#137d78", "F1": "#315ba3"}

    def read_means(study):
        with (output / f"{study}.csv").open(encoding="utf-8-sig") as file:
            return [row for row in csv.DictReader(file)
                    if row["马力"] == "3" and row["随机种子"] == "均值"]

    def draw(study, fields, title, filename, bars=False):
        rows = read_means(study)
        labels = [r["组别"].replace("验证集最大F1", "验证集\n最大 F1") for r in rows]
        # 所有组均为零误报时，在图注中写明，避免绘制全空的柱状图。
        caption = "3 马力测试集    /    各随机种子的平均值    /    单位为 %"
        if "误报率" in fields and all(float(r["误报率"]) == 0 for r in rows):
            fields = [f for f in fields if f != "误报率"]
            caption += "    /    所有组均为零误报"
        positions = np.arange(len(rows))
        fig, axes = plt.subplots(len(fields), 1, figsize=(10, 2.25 * len(fields) + 1.55),
                                 sharex=True, squeeze=False)
        fig.subplots_adjust(left=0.105, right=0.96, top=1-0.92/fig.get_figheight(),
                            bottom=0.83/fig.get_figheight(), hspace=0.34)
        fig.text(0.05, 1-0.38/fig.get_figheight(), title, fontsize=16, weight="bold")
        fig.text(0.05, 1-0.69/fig.get_figheight(), caption,
                 fontsize=10, color="#506b80")
        for ax, field in zip(axes[:, 0], fields):
            values = np.array([float(r[field])*100 for r in rows])
            ax.set_ylabel(field + "（%）")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e5ebef")
            if bars:
                ax.bar(positions, values, width=0.5, color=colors[field])
            elif study == "阈值实验":
                # 横轴前五项是固定值，后三项按各自的验证集确定，故单独用菱形标出。
                ax.plot(positions[:5], values[:5], "o-", color=colors[field])
                ax.axvline(4.5, ls="--", lw=1, color="#abb7c4")
                ax.scatter(positions[5:], values[5:], marker="D", color=colors[field])
            else:
                ax.plot(positions, values, "o-", color=colors[field])
            low = 0 if bars or field != "F1" else max(0, values.min()-0.08)
            span = max(values.max()-low, 0.1)
            ax.set_ylim(low-0.045*span, low+1.30*span)
            bottom, top = ax.get_ylim()
            ax.set_yticks([t for t in ax.get_yticks() if max(0, bottom) <= t <= min(100, top)])
            ax.set_xlim(-0.55, len(rows)-0.45)
            for x, value in enumerate(values):
                ax.annotate(f"{value:.3f}", (x, value), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=10)
        axes[-1, 0].set_xticks(positions, labels)
        axes[-1, 0].set_xlabel({"阈值实验": "固定阈值及验证集选取规则", "卷积核实验": "第一层卷积核长度（点）",
                                "消融实验": "网络配置"}[study])
        fig.savefig(output / filename, dpi=200, bbox_inches="tight", pad_inches=0.2)
        plt.close(fig)

    draw("消融实验", ["误报率", "漏检率"], "移除不同模块后的误报与漏检", "01_消融实验.png", bars=True)
    draw("卷积核实验", ["F1", "误报率", "漏检率"], "第一层卷积核长度与检测性能", "02_卷积核长度.png")
    draw("阈值实验", ["误报率", "漏检率"], "判定阈值与两类错误", "03_阈值与错误率.png")
    draw("阈值实验", ["F1"], "判定阈值与故障类 F1", "04_阈值与F1.png")


def main():
    # 默认运行原来的模型对比。studies 运行后两项实验，plot 仅根据已有表格绘图。
    args = sys.argv[1:]
    output = Path(__file__).with_name("实验结果")
    if args == ["plot"]:
        plot_results(output)
        return

    studies = args[:1] == ["studies"]
    if studies:
        args = args[1:]
    seeds = [int(value) for value in args] if args else random.sample(range(1_000_000), 3)
    if len(set(seeds)) != len(seeds):
        raise ValueError("各次重复实验请指定不同的种子")
    print("CNN 随机种子：", seeds)
    torch.set_num_threads(cnn1d.CPU_THREADS)
    if studies:
        from ablation import ABLATIONS, train_groups, evaluate_groups
        from parameter import kernel_groups

        groups = {**ABLATIONS, **kernel_groups()}
        fitted = {seed: train_groups(seed, groups) for seed in seeds}
        evaluate_groups(fitted, output)
        plot_results(output)
        print("实验表格和图片已保存至", output)
    else:
        run_baseline(seeds)


if __name__ == "__main__":
    main()

