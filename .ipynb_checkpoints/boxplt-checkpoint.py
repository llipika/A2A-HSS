import matplotlib.pyplot as plt
import numpy as np

# 数据
data = [66.31, 65.18, 63.92, 66.04, 66.37, 66.35, 66.16, 63.92, 66.31, 65.18]
labels = ['10-1', '10-2', '10-3', '10-4', '10-5', '5-1', '5-2', '5-3', '5-4', '5-5']  # 纵坐标标签
mean = 65.574
std_dev = 0.931

# 创建图形
plt.figure(figsize=(10, 5))  # 增加高度以容纳纵坐标标签

# 绘制散点图（调整y值使标签垂直分布）
plt.scatter(data, range(len(data)), color='blue', s=50, label='mIoU')  # y值设为0,1,2,...

# 标注均值和标准差
plt.axvline(mean, color='red', linestyle='--', linewidth=2, label=f'Mean = {mean:.3f}')
plt.axvspan(mean - std_dev, mean + std_dev, alpha=0.2, color='gray', label=f'±1 SD = {std_dev:.3f}')

# 设置纵坐标标签
plt.yticks(range(len(data)), labels)  # 设置自定义标签
plt.ylim(-0.5, len(data)-0.5)  # 调整y轴范围

# 调整坐标轴和标签
plt.xlabel("Validation Performance (mIoU)")
plt.ylabel("Experiment ID")
plt.title("NC4k: 5 randomly selected 5-shot results and 5 randomly selected 10-shot results")
plt.legend(loc='upper left')
plt.grid(axis='x', linestyle='--', alpha=0.6)

# 保存图形
plt.savefig("line_plot_NC4k_with_labels.pdf", format="png", dpi=150, bbox_inches="tight")
