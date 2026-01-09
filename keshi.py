import matplotlib.pyplot as plt
import numpy as np

# 假设 pred_uninverse 和 true_uninverse 已经是 numpy 数组
pred = pred_uninverse.flatten()
true = true_uninverse.flatten()

# 创建图
plt.figure(figsize=(15,5))
plt.plot(true, label='真实值', color='blue')
plt.plot(pred, label='预测值', color='red', alpha=0.7)
plt.title('TSMixer 风电功率预测对比', fontsize=16)
plt.xlabel('时间步', fontsize=14)
plt.ylabel('功率 (kW)', fontsize=14)
plt.legend()

# 计算误差
rmse = np.sqrt(np.mean((pred - true)**2))
mae = np.mean(np.abs(pred - true))
plt.text(0.01, 0.95, f'RMSE: {rmse:.2f}\nMAE: {mae:.2f}', transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.6))

plt.show()
