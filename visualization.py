import pandas as pd
import matplotlib.pyplot as plt

# 数据字典，初始化
data = {
    'Communication Rounds': list(range(100)),
    'FedAvg': None,
    'FedProx': None,
    'Moon': None,
    'FedDyn': None,
    'FedOPT': None,
    'FedProto': None,
    'FedProc': None,
    'FVAC': None
}

# 文件路径列表
paths = [
    'experiments/fl_vessel/fedavg/para1_retinal/mean_metrics.csv',
    'experiments/fl_vessel/fedprox/para1_retinal/mean_metrics.csv',
    'experiments/fl_vessel/moon/para1/mean_metrics.csv',
    'experiments/fl_vessel/feddyn/para1/mean_metrics.csv',
    'experiments/fl_vessel/fedopt/para1/mean_metrics.csv',
    'experiments/fl_vessel/fedproto/para1/mean_metrics.csv',
    'experiments/fl_vessel/fedproc/para1/mean_metrics.csv',
    'experiments/fl_vessel/fedowee/para4_retinal/mean_metrics.csv'
]

# 读取每个CSV文件并提取F1值
for path, key in zip(paths, list(data.keys())[1:]):
    df = pd.read_csv(path)
    data[key] = [100 * round(v, 4) for v in df['F1'].tolist()]

# 绘图
plt.figure(figsize=(12, 8))

# 绘制每条折线，减少标记的使用
for method in list(data.keys())[1:]:
    if method == 'FVAC':
        # 设置FVAC的样式：红色，实线，适中的线宽，不加标记
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle='-', color='red', linewidth=2)
    elif method == 'FedAvg':
        # 设置FedAvg的样式：蓝色，实线，细线，不加标记
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle='-', color='blue', linewidth=2)
    elif method == 'FedProx':
        # 设置FedProx的样式：绿色，实线，细线，不加标记
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle='-', color='green', linewidth=2)
    elif method == 'Moon':
        # 设置Moon的样式：橙色，虚线
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle='--', color='orange', linewidth=2)
    elif method == 'FedDyn':
        # 设置FedDyn的样式：紫色，点线
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle=':', color='purple', linewidth=2)
    elif method == 'FedOPT':
        # 设置FedOPT的样式：青色，虚线
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle='--', color='teal', linewidth=2)
    elif method == 'FedProto':
        # 设置FedProto的样式：棕色，点线
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle='-.', color='brown', linewidth=2)
    elif method == 'FedProc':
        # 设置FedProc的样式：蓝色，实线
        plt.plot(data['Communication Rounds'], data[method], label=method, linestyle='-', color='cyan', linewidth=2)

# 设置坐标轴标签和标题
plt.xlabel("Communication Rounds", fontsize=16)
plt.ylabel("Dice Score (%)", fontsize=16)
plt.title("Comparison of Dice Scores Across Methods", fontsize=18)

# 图例
plt.legend(loc='lower right', fontsize=14)

# 调整坐标轴范围
plt.ylim(60, 80)
plt.xlim(0, 99)

# 网格
plt.grid(True, linestyle='--', alpha=0.5)

# 显示图形
plt.tight_layout()
plt.savefig("dice_score_comparison.pdf", dpi=300)
plt.show()
