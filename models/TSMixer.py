import torch
import torch.nn as nn

# 简单 ResBlock 示例，如果你有自己的 ResBlock，可保持原样
class ResBlock(nn.Module):
    def __init__(self, d_model):
        super(ResBlock, self).__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(d_model, d_model)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return x + out  # 残差连接

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.layer = configs.e_layers
        self.pred_len = configs.pred_len

        # 将输入特征维度映射到隐藏维度 d_model
        self.channel = nn.Linear(configs.enc_in, configs.d_model)

        # ResBlock 使用 d_model
        self.model = nn.ModuleList([ResBlock(configs.d_model) for _ in range(configs.e_layers)])

        # 最后投影到预测长度
        self.projection = nn.Linear(configs.d_model, configs.pred_len)#self.projection = nn.Linear(configs.d_model, configs.pred_len)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # x_enc: [B, L, D]
        x_enc = self.channel(x_enc)  # [B, L, d_model]
        for i in range(self.layer):
            x_enc = self.model[i](x_enc)

        # [B, L, d_model] -> [B, pred_len, L] -> [B, pred_len, L] -> [B, pred_len, D] 
        enc_out = self.projection(x_enc)#enc_out = self.projection(x_enc.transpose(1, 2)).transpose(1, 2)
        return enc_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            raise ValueError('Only forecast tasks implemented yet')


'''class ResBlock(nn.Module):
    def __init__(self, configs):
        super(ResBlock, self).__init__()
        # 时间维度
        self.temporal = nn.Sequential(
            nn.Linear(configs.seq_len, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.seq_len),
            nn.Dropout(configs.dropout)
        )
        # 特征维度
        self.channel = nn.Sequential(
            nn.Linear(configs.enc_in, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.enc_in),
            nn.Dropout(configs.dropout)
        )

    def forward(self, x):
        # x: [B, L, D]
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.channel(x)

        return x


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.layer = configs.e_layers
        self.model = nn.ModuleList([ResBlock(configs)
                                    for _ in range(configs.e_layers)])
        self.pred_len = configs.pred_len
        self.projection = nn.Linear(configs.enc_in, configs.c_out)#self.projection = nn.Linear(configs.d_model, configs.c_out)  # 动态匹配目标变量数#self.projection = nn.Linear(configs.seq_len, configs.pred_len)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):

        # x: [B, L, D]
        for i in range(self.layer):
            x_enc = self.model[i](x_enc)
            
        enc_out = self.projection(x_enc) #enc_out = self.projection(x_enc.transpose(1, 2)).transpose(1, 2)

        return enc_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:#if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            raise ValueError('Only forecast tasks implemented yet')'''
