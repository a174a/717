import pandas as pd
import numpy as np
from scipy.special import erf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

import torch
print(torch.__version__)
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

plt.rc('font', family='Arial')
plt.style.use("ggplot")

from models import TimesNet
from utils.timefeatures import time_features

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

VAR_FLOOR = 1e-3

def gaussian_nll_loss(mu, log_var, y, var_floor=1e-3):
    log_var = torch.clamp(log_var, -8.0, 5.0)
    var = torch.exp(log_var) + var_floor
    nll = 0.5 * ((y - mu)**2 / var + torch.log(var) + np.log(2*np.pi))
    return nll.mean()
def gaussian_nll_from_var(mu, var, y, var_floor=1e-6):
    var = torch.clamp(var, min=var_floor)
    nll = 0.5 * ((y - mu) ** 2 / var + torch.log(var) + np.log(2 * np.pi))
    return nll.mean()
def gaussian_crps(mu, std, y, eps=1e-6):
    std = np.clip(std, eps, None)
    z = (y - mu) / std
    # 标准正态 pdf 和 cdf
    pdf = 1.0 / np.sqrt(2 * np.pi) * np.exp(-0.5 * z ** 2)
    cdf = 0.5 * (1 + erf(z / np.sqrt(2)))
    crps = std * (z * (2 * cdf - 1) + 2 * pdf - 1.0 / np.sqrt(np.pi))
    return np.mean(crps)


def tslib_data_loader(window, length_size, batch_size, data, data_mark, drop_last=True):#def tslib_data_loader(window, length_size, batch_size, data, data_mark):
    seq_len = window
    sequence_length = seq_len + length_size

    result = np.array([data[i: i + sequence_length]
                       for i in range(len(data) - sequence_length + 1)])
    result_mark = np.array([data_mark[i: i + sequence_length]
                            for i in range(len(data_mark) - sequence_length + 1)])

    x_temp = result[:, :-length_size]
    y_temp = result[:, -(length_size + int(window / 2)):]
    x_temp_mark = result_mark[:, :-length_size]
    y_temp_mark = result_mark[:, -(length_size + int(window / 2)):]

    x_temp = torch.tensor(x_temp, dtype=torch.float32)
    y_temp = torch.tensor(y_temp, dtype=torch.float32)
    x_temp_mark = torch.tensor(x_temp_mark, dtype=torch.float32)
    y_temp_mark = torch.tensor(y_temp_mark, dtype=torch.float32)

    ds = TensorDataset(x_temp, y_temp, x_temp_mark, y_temp_mark)
    dataloader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=drop_last
    )


    return dataloader, x_temp, y_temp, x_temp_mark, y_temp_mark


def model_train(net, train_loader, length_size, optimizer, criterion, num_epochs, device, print_train=False):
    train_loss = []
    print_frequency = num_epochs / 20

    for epoch in range(num_epochs):
        total_train_loss = 0
        net.train()

        for datapoints, labels, datapoints_mark, labels_mark in train_loader:
            datapoints = datapoints.to(device)
            labels = labels.to(device)
            datapoints_mark = datapoints_mark.to(device)
            labels_mark = labels_mark.to(device)

            optimizer.zero_grad()
            mu, log_var = net(
                datapoints,
                datapoints_mark,
                None,
                None,
                None
            )

            labels = labels[:, -length_size:, :]
            nll_loss = gaussian_nll_loss(mu, log_var, labels, var_floor=VAR_FLOOR)#nll_loss = gaussian_nll_loss(mu, log_var, labels)
            #var_reg = 1e-4 * torch.mean(log_var ** 2)
            loss = nll_loss
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_loss.append(avg_train_loss)

        if print_train and (epoch + 1) % print_frequency == 0:
            print(f"Epoch: {epoch + 1}, Train Loss: {avg_train_loss:.6f}")

    return net, train_loss, epoch + 1


def cal_eval(y_real, y_pred):
    y_real, y_pred = np.array(y_real).ravel(), np.array(y_pred).ravel()

    r2 = r2_score(y_real, y_pred)
    mse = mean_squared_error(y_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    mae = mean_absolute_error(y_real, y_pred)
    mape = mean_absolute_percentage_error(y_real, y_pred) * 100

    return pd.DataFrame(
        {'R2': r2, 'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape},
        index=['Eval']
    )

def prediction_interval_coverage(y_true, mu, std, alpha=0.95):
    """
    y_true, mu, std: numpy array, shape [N, L, 1] or flattened
    alpha: 置信水平（0.95）
    """
    z = 1.96  # 95% Gaussian
    lower = mu - z * std
    upper = mu + z * std

    covered = (y_true >= lower) & (y_true <= upper)
    coverage = covered.mean()

    interval_width = (upper - lower).mean()

    return coverage, interval_width



# ======================= 数据处理 =======================

df = pd.read_csv('/root/jupyter/timenet/data/Wind speed dataset_shanghai Donghai wind farm.csv')

df['date'] = pd.to_datetime(df[['Year', 'Month', 'Day', 'Hour', 'Minute']])
df = df.sort_values('date').reset_index(drop=True)

print("\n=== 数据时间间隔检查 ===")
# 计算连续时间点之间的差异
time_diffs = df['date'].diff().dropna()
print(f"时间间隔统计:")
print(f"  最小值: {time_diffs.min()}")
print(f"  最大值: {time_diffs.max()}")
if len(time_diffs) > 0:
    print(f"  众数: {time_diffs.mode()[0]}")
print(f"  唯一值: {time_diffs.unique()}")

# 检查分钟值的分布
print(f"\n=== 分钟值分布 ===")
minute_values = df['date'].dt.minute
print(f"唯一的分钟值: {sorted(minute_values.unique())}")
print(f"分钟值计数:")
print(minute_values.value_counts().sort_index())
# 采样间隔（众数）= 一步是多少分钟
dt = time_diffs.mode()[0]
dt_min = dt.total_seconds() / 60
print(f"\n>>> 采样间隔（一步）= {dt} = {dt_min:.0f} 分钟")

# 任务换算：过去3h预测未来15min
window = int(round(180 / dt_min))
length_size = int(round(15 / dt_min))
print(f">>> 过去3h -> window = {window} 步")
print(f">>> 未来15min -> length_size = {length_size} 步")


data = df[['wind speed (m/s)']].values

df_stamp = df[['date']].copy()
data_stamp = time_features(df_stamp, timeenc=1, freq='t')

scaler = MinMaxScaler()
data_norm = scaler.fit_transform(data)

data_length = len(data_norm)
train_ratio = 0.7

data_train = data_norm[:int(train_ratio * data_length)]
data_train_mark = data_stamp[:int(train_ratio * data_length)]

data_test = data_norm[int(train_ratio * data_length):]
data_test_mark = data_stamp[int(train_ratio * data_length):]


# ======================= DataLoader =======================

window = 36
length_size = 12
batch_size = 16
train_loader, x_train, y_train, x_train_mark, y_train_mark = tslib_data_loader(
    window, length_size, batch_size, data_train, data_train_mark,
    drop_last=True
)
print("\n>>> 验证切片是否符合任务")
print("window =", window, "length_size =", length_size)
print("x_train shape =", x_train.shape)   # 第二维应等于 window
print("y_train shape =", y_train.shape)   # 第二维应等于 window//2 + length_size

# 再看一条样本的真实时间跨度（最硬核）
i = 0
print("历史覆盖:", df['date'].iloc[i], "->", df['date'].iloc[i + window - 1])
print("预测覆盖:", df['date'].iloc[i + window], "->", df['date'].iloc[i + window + length_size - 1])

test_loader, x_test, y_test, x_test_mark, y_test_mark = tslib_data_loader(
    window, length_size, batch_size, data_test, data_test_mark,
    drop_last=False
)

print("enc_in =", 1)                 # 或者下面模型配置后再 print
print("x_train shape =", x_train.shape)
print("y_train shape =", y_train.shape)
# ======================= 模型配置 =======================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Config:
    def __init__(self):
        self.seq_len = window
        self.label_len = window // 2
        self.pred_len = length_size
        self.freq = 't'

        self.enc_in = 1
        self.dec_in = 1
        self.c_out = 1

        self.d_model = 64
        self.n_heads = 8
        self.e_layers = 2
        self.d_layers = 1
        self.d_ff = 128
        self.dropout = 0.1
        self.activation = 'gelu'

        self.top_k = 5
        self.num_kernels = 6

        self.embed = 'timeF'
        self.output_attention = 0
        self.distil = 1
        self.task_name = 'short_term_forecast'


config = Config()
net = TimesNet.Model(config).to(device)

criterion = None  # 不再使用 MSE #criterion = nn.MSELoss().to(device)
optimizer = optim.Adam(net.parameters(), lr=1e-4)

trained_model, train_loss, _ = model_train(
    net, train_loader, length_size, optimizer, criterion,
    num_epochs=100, device=device, print_train=True
)

# ======================= MC Dropout 不确定性估计 =======================

trained_model.eval()
for m in trained_model.modules():
    if isinstance(m, nn.Dropout):
        m.train()
T = 20                  # MC 采样次数

mu_list = []
log_var_list = []

with torch.no_grad():
    for _ in range(T):
        batch_mu = []
        batch_log_var = []

        for x_batch, _, x_mark_batch, _ in test_loader:
            x_batch = x_batch.to(device)
            x_mark_batch = x_mark_batch.to(device)

            mu, log_var = trained_model(
                x_batch,
                x_mark_batch,
                None,
                None,
                None
            )

            batch_mu.append(mu.cpu())
            batch_log_var.append(log_var.cpu())

        # 每一次 MC → 整个 test set
        mu_list.append(torch.cat(batch_mu, dim=0))         # [N, L, 1]
        log_var_list.append(torch.cat(batch_log_var, dim=0))

# [T, N, L, 1]
mu_stack = torch.stack(mu_list, dim=0)
log_var_stack = torch.stack(log_var_list, dim=0)

# 预测均值
mu_mean = mu_stack.mean(dim=0)

# epistemic uncertainty
epistemic_var = mu_stack.var(dim=0, unbiased=True)

# aleatoric uncertainty
aleatoric_var = torch.exp(log_var_stack.mean(dim=0)) + VAR_FLOOR
#aleatoric_var = torch.exp(log_var_stack.mean(dim=0)) + var_floor

# total uncertainty
total_var = epistemic_var + aleatoric_var
y_true_test = y_test[:, -length_size:, :]          # [N, L, 1]

nll_total = gaussian_nll_from_var(
    mu=mu_mean,            # [N, L, 1]
    var=total_var,         # [N, L, 1]
    y=y_true_test          # [N, L, 1]
).item()

print(f"\n=== UQ Evaluation Metrics ===")
print(f"Test NLL (using total predictive variance): {nll_total:.6f}")

# 2) PICP & MPIW (95% 置信区间，calib_factor = 1.0)
mu_np = mu_mean.numpy()                              # [N, L, 1]
true_np = y_true_test.numpy()                        # [N, L, 1]
std_np = np.sqrt(total_var.numpy())                  # [N, L, 1]

picp_95, mpiw_95 = prediction_interval_coverage(
    y_true=true_np,
    mu=mu_np,
    std=std_np,
    alpha=0.95
)

print(f"95% PICP (calib_factor=1.0): {picp_95:.3f}")
print(f"95% MPIW (mean interval width, normalized space): {mpiw_95:.6f}")

# 3) CRPS（基于高斯 closed-form）
crps_mean = gaussian_crps(mu_np, std_np, true_np)
print(f"Gaussian CRPS (mean): {crps_mean:.6f}")
print(
    "log_var stats (mean / min / max):",
    log_var_stack.mean().item(),
    log_var_stack.min().item(),
    log_var_stack.max().item()
)

print(
    "uncertainty stats (epistemic / aleatoric):",
    epistemic_var.mean().item(),
    aleatoric_var.mean().item()
)


# 校准 factor，观察 coverage
pred = mu_mean.numpy()
true = y_test[:, -length_size:, :].detach().cpu().numpy()
print("pred shape:", pred.shape)
print("true shape:", true.shape)
#true = y_test[:, -length_size:, :].cpu().numpy()
for calib_factor in [1.0, 1.5, 2.0, 2.5, 3.0]:
    total_std = torch.sqrt(total_var * calib_factor)
    coverage, interval_width = prediction_interval_coverage(
        y_true=true,
        mu=pred,
        std=total_std.numpy(),
        alpha=0.95
    )
    print(f"Calibration: {calib_factor}, 95% PI Coverage: {coverage:.3f}, Mean Interval Width: {interval_width:.3f}")
print("前10步 mu_mean:", mu_mean[0, :10, 0].numpy())
print("前10步 total_std:", torch.sqrt(total_var)[0, :10, 0].numpy())
print("前10步 mu:", mu_mean[0,:10,0].numpy())

pred = mu_mean.numpy().reshape(-1, 1)
true = y_test[:, -length_size:, :].cpu().numpy().reshape(-1, 1)

calib_factor_plot = 2.0
total_std_plot = np.sqrt((total_var.numpy() * calib_factor_plot)).reshape(-1, 1)

lower = pred - 1.96 * total_std_plot
upper = pred + 1.96 * total_std_plot

pred_inv  = scaler.inverse_transform(pred)
true_inv  = scaler.inverse_transform(true)
lower_inv = scaler.inverse_transform(lower)
upper_inv = scaler.inverse_transform(upper)

plt.figure(figsize=(12,4))
x = np.arange(200)
y_true  = true_inv[:200].reshape(-1)   # 或 .ravel()
y_pred  = pred_inv[:200].reshape(-1)
y_low   = lower_inv[:200].reshape(-1)
y_up    = upper_inv[:200].reshape(-1)

plt.plot(x, y_true, label="True")
plt.plot(x, y_pred, label="Pred Mean")
plt.fill_between(x, y_low, y_up, alpha=0.3, label="95% PI")
plt.title("Prediction with 95% Prediction Interval (first 200)")
plt.legend()
plt.show()

df_eval = cal_eval(true_inv, pred_inv)
print(df_eval)

df_result = pd.DataFrame({'Real': true_inv.flatten(), 'Predict': pred_inv.flatten()})
df_result.to_csv('TimesNet_wind_univariate_result.csv', index=False)

df_result.iloc[:200].plot(figsize=(12, 4), title='TimesNet Wind Speed Prediction (first 200)')#df_result.plot(figsize=(12, 4), title='TimesNet Wind Speed Prediction')
plt.show()
