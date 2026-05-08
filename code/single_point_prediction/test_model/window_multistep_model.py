"""
窗口多步预测模型
使用历史窗口数据预测未来多个时间槽的在场状态

输入: 过去N个时间槽的特征序列
输出: 未来M个时间槽的在场预测

支持的模型架构:
- MLP: 展平历史窗口，简单快速
- LSTM: 捕捉时序依赖，推荐使用
- GRU: 类似LSTM，参数更少
- CNN: 捕捉局部模式
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class WindowMultistepPredictor(pl.LightningModule):
    """
    窗口多步预测模型
    使用历史窗口预测未来多个时间槽
    """
    
    def __init__(
        self,
        input_dim,
        window_size=8,
        num_future_slots=4,
        model_type='lstm',  # 'mlp', 'lstm', 'gru', 'cnn'
        hidden_dims=[128, 64],
        lstm_hidden=64,
        lstm_layers=2,
        dropout=0.3,
        pos_weight=1.0,
        learning_rate=0.001,
        bidirectional=True
    ):
        """
        Args:
            input_dim: 每个时间点的特征维度
            window_size: 历史窗口大小（时间槽数量）
            num_future_slots: 预测未来的时间槽数量
            model_type: 模型类型 ('mlp', 'lstm', 'gru', 'cnn')
            hidden_dims: 全连接层维度
            lstm_hidden: LSTM隐藏层维度
            lstm_layers: LSTM层数
            dropout: Dropout比例
            pos_weight: 正样本权重
            learning_rate: 学习率
            bidirectional: LSTM是否使用双向
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.input_dim = input_dim
        self.window_size = window_size
        self.num_future_slots = num_future_slots
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.pos_weight = torch.tensor([pos_weight])
        
        # 根据模型类型构建网络
        if model_type == 'mlp':
            self._build_mlp(input_dim, window_size, hidden_dims, dropout)
        elif model_type == 'lstm':
            self._build_lstm(input_dim, lstm_hidden, lstm_layers, hidden_dims, dropout, bidirectional)
        elif model_type == 'gru':
            self._build_gru(input_dim, lstm_hidden, lstm_layers, hidden_dims, dropout, bidirectional)
        elif model_type == 'cnn':
            self._build_cnn(input_dim, window_size, hidden_dims, dropout)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 损失函数
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        
        # 记录
        self.training_step_outputs = []
        self.validation_step_outputs = []
    
    def _build_mlp(self, input_dim, window_size, hidden_dims, dropout):
        """构建MLP模型（展平窗口）"""
        layers = []
        prev_dim = input_dim * window_size
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, self.num_future_slots))
        self.network = nn.Sequential(*layers)
    
    def _build_lstm(self, input_dim, lstm_hidden, lstm_layers, hidden_dims, dropout, bidirectional):
        """构建LSTM模型"""
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = lstm_hidden * 2 if bidirectional else lstm_hidden
        
        # 全连接层
        fc_layers = []
        prev_dim = lstm_output_dim
        
        for hidden_dim in hidden_dims:
            fc_layers.append(nn.Linear(prev_dim, hidden_dim))
            fc_layers.append(nn.BatchNorm1d(hidden_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        fc_layers.append(nn.Linear(prev_dim, self.num_future_slots))
        self.fc = nn.Sequential(*fc_layers)
    
    def _build_gru(self, input_dim, lstm_hidden, lstm_layers, hidden_dims, dropout, bidirectional):
        """构建GRU模型"""
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        gru_output_dim = lstm_hidden * 2 if bidirectional else lstm_hidden
        
        fc_layers = []
        prev_dim = gru_output_dim
        
        for hidden_dim in hidden_dims:
            fc_layers.append(nn.Linear(prev_dim, hidden_dim))
            fc_layers.append(nn.BatchNorm1d(hidden_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        fc_layers.append(nn.Linear(prev_dim, self.num_future_slots))
        self.fc = nn.Sequential(*fc_layers)
    
    def _build_cnn(self, input_dim, window_size, hidden_dims, dropout):
        """构建1D-CNN模型"""
        self.conv_layers = nn.Sequential(
            # Conv1: (batch, input_dim, window_size) -> (batch, 64, window_size)
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Conv2: (batch, 64, window_size) -> (batch, 128, window_size)
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 减半
            nn.Dropout(dropout),
        )
        
        conv_output_dim = 128 * (window_size // 2)
        
        fc_layers = []
        prev_dim = conv_output_dim
        
        for hidden_dim in hidden_dims:
            fc_layers.append(nn.Linear(prev_dim, hidden_dim))
            fc_layers.append(nn.BatchNorm1d(hidden_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        fc_layers.append(nn.Linear(prev_dim, self.num_future_slots))
        self.fc = nn.Sequential(*fc_layers)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (batch_size, window_size, input_dim)
            
        Returns:
            logits: (batch_size, num_future_slots)
        """
        if self.model_type == 'mlp':
            # 展平: (batch, window, features) -> (batch, window * features)
            x_flat = x.view(x.size(0), -1)
            return self.network(x_flat)
        
        elif self.model_type == 'lstm':
            # LSTM: (batch, window, features) -> (batch, lstm_hidden)
            lstm_out, (h_n, c_n) = self.lstm(x)
            # 使用最后一个时间步的输出
            last_output = lstm_out[:, -1, :]
            return self.fc(last_output)
        
        elif self.model_type == 'gru':
            gru_out, h_n = self.gru(x)
            last_output = gru_out[:, -1, :]
            return self.fc(last_output)
        
        elif self.model_type == 'cnn':
            # CNN需要 (batch, features, window)
            x_t = x.transpose(1, 2)
            conv_out = self.conv_layers(x_t)
            conv_flat = conv_out.view(conv_out.size(0), -1)
            return self.fc(conv_flat)
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        x, y = batch  # x: (batch, window, features), y: (batch, num_future_slots)
        logits = self(x)
        
        # 计算每个时间槽的损失
        total_loss = 0
        valid_slots = 0
        
        for slot_idx in range(self.num_future_slots):
            slot_logits = logits[:, slot_idx]
            slot_labels = y[:, slot_idx]
            
            valid_mask = ~torch.isnan(slot_labels)
            if valid_mask.sum() > 0:
                loss = self.loss_fn(slot_logits[valid_mask], slot_labels[valid_mask])
                total_loss += loss
                valid_slots += 1
        
        if valid_slots > 0:
            total_loss = total_loss / valid_slots
        
        self.log('train_loss', total_loss, prog_bar=True, on_step=False, on_epoch=True)
        
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            self.training_step_outputs.append({
                'preds': preds.detach(),
                'targets': y.detach()
            })
        
        return total_loss
    
    def on_train_epoch_end(self):
        """训练epoch结束"""
        if len(self.training_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.training_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.training_step_outputs])
        
        for slot_idx in range(self.num_future_slots):
            slot_preds = all_preds[:, slot_idx]
            slot_targets = all_targets[:, slot_idx]
            
            valid_mask = ~torch.isnan(slot_targets)
            if valid_mask.sum() == 0:
                continue
            
            slot_preds = slot_preds[valid_mask].cpu().numpy()
            slot_targets = slot_targets[valid_mask].cpu().numpy()
            
            acc = accuracy_score(slot_targets, slot_preds)
            try:
                f1 = f1_score(slot_targets, slot_preds, zero_division=0)
            except:
                f1 = 0.0
            
            minutes = (slot_idx + 1) * 15
            self.log(f'train_acc_{minutes}min', acc)
            self.log(f'train_f1_{minutes}min', f1)
        
        self.training_step_outputs.clear()
    
    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        x, y = batch
        logits = self(x)
        
        total_loss = 0
        valid_slots = 0
        
        for slot_idx in range(self.num_future_slots):
            slot_logits = logits[:, slot_idx]
            slot_labels = y[:, slot_idx]
            
            valid_mask = ~torch.isnan(slot_labels)
            if valid_mask.sum() > 0:
                loss = self.loss_fn(slot_logits[valid_mask], slot_labels[valid_mask])
                total_loss += loss
                valid_slots += 1
        
        if valid_slots > 0:
            total_loss = total_loss / valid_slots
        
        self.log('val_loss', total_loss, prog_bar=True, on_step=False, on_epoch=True)
        
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        self.validation_step_outputs.append({
            'preds': preds.detach(),
            'targets': y.detach()
        })
        
        return total_loss
    
    def on_validation_epoch_end(self):
        """验证epoch结束"""
        if len(self.validation_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])
        
        avg_f1 = 0
        for slot_idx in range(self.num_future_slots):
            slot_preds = all_preds[:, slot_idx]
            slot_targets = all_targets[:, slot_idx]
            
            valid_mask = ~torch.isnan(slot_targets)
            if valid_mask.sum() == 0:
                continue
            
            slot_preds = slot_preds[valid_mask].cpu().numpy()
            slot_targets = slot_targets[valid_mask].cpu().numpy()
            
            acc = accuracy_score(slot_targets, slot_preds)
            try:
                prec = precision_score(slot_targets, slot_preds, zero_division=0)
                rec = recall_score(slot_targets, slot_preds, zero_division=0)
                f1 = f1_score(slot_targets, slot_preds, zero_division=0)
            except:
                prec = rec = f1 = 0.0
            
            minutes = (slot_idx + 1) * 15
            self.log(f'val_acc_{minutes}min', acc, prog_bar=True)
            self.log(f'val_f1_{minutes}min', f1, prog_bar=True)
            self.log(f'val_prec_{minutes}min', prec)
            self.log(f'val_rec_{minutes}min', rec)
            
            avg_f1 += f1
        
        avg_f1 = avg_f1 / self.num_future_slots
        self.log('val_f1_avg', avg_f1, prog_bar=True)
        
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        """配置优化器"""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss'
            }
        }
    
    def predict_step(self, batch, batch_idx):
        """预测步骤"""
        x, y = batch
        logits = self(x)
        probs = torch.sigmoid(logits)
        return probs, y
