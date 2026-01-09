# -*- coding: utf-8 -*-
#10T为4
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

plt.rc('font', family='Arial')
plt.style.use("ggplot")

from models import TSMixer
from utils.timefeatures import time_features

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ----------------------------- 数据加载器 -----------------------------
def tslib_data_loader(window, length_size, batch_size, data, data_mark, enc_in, c_out=1):
    """
    数据加载器
    """
    seq_len = window
    sequence_length = seq_len + length_size
    result = np.array([data[i: i + sequence_length] for i in range(len(data) - sequence_length + 1)])
    result_mark = np.array([data_mark[i: i + sequence_length] for i in range(len(data) - sequence_length + 1)])

    # 划分x与y
    x_temp = result[:, :-length_size, :enc_in]  # 保证输入维度一致
    y_temp = result[:, -length_size:, :c_out]

    x_temp_mark = result_mark[:, :-length_size]
    y_temp_mark = result_mark[:, -length_size:]

    x_temp = torch.tensor(x_temp, dtype=torch.float32)
    y_temp = torch.tensor(y_temp, dtype=torch.float32)
    x_temp_mark = torch.tensor(x_temp_mark, dtype=torch.float32)
    y_temp_mark = torch.tensor(y_temp_mark, dtype=torch.float32)

    ds = TensorDataset(x_temp, y_temp, x_temp_mark, y_temp_mark)
    dataloader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    return dataloader, x_temp, y_temp, x_temp_mark, y_temp_mark

# ----------------------------- 模型训练 -----------------------------
def model_train_val(net, train_loader, val_loader, length_size, optimizer, criterion, scheduler, num_epochs, device, early_patience=0.15, print_train=False):
    train_loss, val_loss = [], []
    early_patience_epochs = int(early_patience * num_epochs)
    best_val_loss = float('inf')
    early_stop_counter = 0

    for epoch in range(num_epochs):
        total_train_loss = 0
        net.train()
        for datapoints, labels, datapoints_mark, labels_mark in train_loader:
            datapoints, labels, datapoints_mark, labels_mark = datapoints.to(device), labels.to(device), datapoints_mark.to(device), labels_mark.to(device)
            optimizer.zero_grad()
            preds = net(datapoints, datapoints_mark, labels, labels_mark, None).squeeze()
            labels = labels[:, -length_size:, :].squeeze()
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_loss.append(avg_train_loss)

        with torch.no_grad():
            total_val_loss = 0
            for val_x, val_y, val_x_mark, val_y_mark in val_loader:
                val_x, val_y, val_x_mark, val_y_mark = val_x.to(device), val_y.to(device), val_x_mark.to(device), val_y_mark.to(device)
                pred_val_y = net(val_x, val_x_mark, val_y, val_y_mark, None).squeeze()
                val_y = val_y[:, -length_size:, :].squeeze()
                val_loss_batch = criterion(pred_val_y, val_y)
                total_val_loss += val_loss_batch.item()
            avg_val_loss = total_val_loss / len(val_loader)
            val_loss.append(avg_val_loss)
            scheduler.step(avg_val_loss)

        if print_train and (epoch + 1) % max(1, num_epochs // 20) == 0:
            print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        # Early stop
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= early_patience_epochs:
                print(f'Early stopping at epoch {epoch+1}')
                break

    net.train()
    return net, train_loss, val_loss, epoch+1

# ----------------------------- 评估函数 -----------------------------
def nmae(y_true, y_pred, rated_power):
    return np.mean(np.abs(y_true - y_pred)) / rated_power

def nrmse(y_true, y_pred, rated_power):
    return np.sqrt(np.mean((y_true - y_pred)**2)) / rated_power

def cal_eval(y_real, y_pred, rated_power=1550):
    y_real, y_pred = np.array(y_real).ravel(), np.array(y_pred).ravel()
    r2 = r2_score(y_real, y_pred)
    mse = mean_squared_error(y_real, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_real, y_pred)
    nmae_value = nmae(y_real, y_pred, rated_power)
    nrmse_value = nrmse(y_real, y_pred, rated_power)
    return pd.DataFrame({'R2': r2, 'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'NMAE': nmae_value, 'NRMSE': nrmse_value}, index=['Eval'])

# ----------------------------- 数据读取与处理 -----------------------------
df = pd.read_csv('data/sdwpf_baidukddcup2022_full.csv')  # 替换为你的文件路径
df["datetime"] = pd.to_datetime("2022-01-01 " + df["Tmstamp"]) + pd.to_timedelta(df["Day"] - 1, unit="D")
df_stamp = pd.DataFrame({"date": df["datetime"]})
#df_stamp = pd.DataFrame({"date": pd.to_datetime(df["Time"])})  # 直接使用Time列
data_stamp = time_features(df_stamp, timeenc=1, freq='10T')

# 保留数值列
data = df.drop(columns=["Time", "Day", "Tmstamp"], errors="ignore")#data = df.drop(columns=["Time"], errors="ignore")  # 只删除Time列#data = df.drop(columns=["Time", "Day", "Tmstamp"], errors="ignore")
data = data.apply(pd.to_numeric, errors="coerce").fillna(method="ffill").fillna(method="bfill")
data_target = data['Patv']

input_dim = data.shape[1]
window = 30
length_size = 1
batch_size = 32

# ----------------------------- 数据集划分 -----------------------------
scaler = MinMaxScaler()
data_inverse = scaler.fit_transform(np.array(data))
data_length = len(data_inverse)
train_ratio, val_ratio = 0.6, 0.8
train_size = int(data_length*train_ratio)
val_size = int(data_length*val_ratio)

data_train = data_inverse[:train_size, :]
data_train_mark = data_stamp[:train_size, :]
data_val = data_inverse[train_size: val_size, :]
data_val_mark = data_stamp[train_size: val_size, :]
data_test = data_inverse[val_size:, :]
data_test_mark = data_stamp[val_size:, :]

train_loader, x_train, y_train, x_train_mark, y_train_mark = tslib_data_loader(window, length_size, batch_size, data_train, data_train_mark, input_dim, c_out=1)
val_loader, x_val, y_val, x_val_mark, y_val_mark = tslib_data_loader(window, length_size, batch_size, data_val, data_val_mark, input_dim, c_out=1)
test_loader, x_test, y_test, x_test_mark, y_test_mark = tslib_data_loader(window, length_size, batch_size, data_test, data_test_mark, input_dim, c_out=1)

# ----------------------------- 模型配置 -----------------------------
class Config:
    def __init__(self):
        self.enc_in = input_dim
        self.dec_in = input_dim
        self.c_out = 1
        self.seq_len = window
        self.pred_len = length_size
        self.d_model = 64
        self.e_layers = 2
        self.dropout = 0.1
        self.task_name = 'long_term_forecast'

config = Config()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = TSMixer.Model(config).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(net.parameters(), lr=1e-5)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=int(0.25*100))

# ----------------------------- 训练 -----------------------------
trained_model, train_loss, val_loss, final_epoch = model_train_val(
    net, train_loader, val_loader, length_size, optimizer, criterion, scheduler,
    num_epochs=100, device=device, early_patience=0.2, print_train=True
)

# ----------------------------- 预测 -----------------------------
trained_model.eval()
pred = trained_model(x_test.to(device), x_test_mark.to(device), y_test.to(device), y_test_mark.to(device))
true = y_test[:, -length_size:, :].detach().cpu()
pred = pred.detach().cpu()

# 调整维度
true = true[:, :, -1]
pred = pred[:, :, -1]

# ----------------------------- 反归一化 -----------------------------
# 单独为目标列创建 scaler，避免维度不匹配
target_scaler = MinMaxScaler()
_ = target_scaler.fit(np.array(data_target).reshape(-1, 1))  # 只拟合目标列

# 反归一化预测值和真实值
true_uninverse = target_scaler.inverse_transform(true.reshape(-1, 1))
pred_uninverse = target_scaler.inverse_transform(pred.reshape(-1, 1))


# 评估
df_eval = cal_eval(true_uninverse, pred_uninverse)
print(df_eval)

# 可视化
pd.DataFrame({'Predict': pred_uninverse.flatten(), 'Real': true_uninverse.flatten()}).plot(figsize=(12,4))
plt.title('TSMixer Result')
plt.show()

# 保存结果
result_df = pd.DataFrame({'真实值': true_uninverse.flatten(), '预测值': pred_uninverse.flatten()})
result_df.to_csv('真实值与预测值6.csv', index=False, encoding='utf-8')
print('真实值和预测值已保存到真实值与预测值6.csv文件中。')
