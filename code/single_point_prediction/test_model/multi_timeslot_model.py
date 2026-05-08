"""
多时间槽预测模型
预测未来多个时间槽的在场状态

与单点预测的区别：
- 单点预测: 预测当前时刻
- 多时间槽预测: 预测未来1个或多个时间槽（15分钟、30分钟等）
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class MultiTimeslotPredictor(pl.LightningModule):
    """
    多时间槽预测模型
    可以同时预测未来多个时间槽的在场状态
    """
    
    def __init__(
        self,
        input_dim,
        num_future_slots=2,  # 预测未来几个时间槽（默认2个：15min和30min）
        hidden_dims=[128, 64, 32],
        dropout=0.3,
        pos_weight=1.0,
        learning_rate=0.001,
        use_batch_norm=True,
        activation='relu',
        use_shared_layers=True  # 是否使用共享层
    ):
        """
        Args:
            input_dim: 输入特征维度
            num_future_slots: 预测未来的时间槽数量（1=15min, 2=30min, 3=45min...）
            hidden_dims: 隐藏层维度列表
            dropout: Dropout比例
            pos_weight: 正样本权重（处理类别不平衡）
            learning_rate: 学习率
            use_batch_norm: 是否使用Batch Normalization
            activation: 激活函数类型
            use_shared_layers: 是否对所有时间槽使用共享的隐藏层
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.num_future_slots = num_future_slots
        self.learning_rate = learning_rate
        self.pos_weight = torch.tensor([pos_weight])
        self.use_shared_layers = use_shared_layers
        
        # 选择激活函数
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'leaky_relu':
            act_fn = nn.LeakyReLU
        elif activation == 'elu':
            act_fn = nn.ELU
        else:
            raise ValueError(f"不支持的激活函数: {activation}")
        
        # 构建共享的特征提取层
        shared_layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            shared_layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if use_batch_norm:
                shared_layers.append(nn.BatchNorm1d(hidden_dim))
            
            shared_layers.append(act_fn())
            shared_layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        self.shared_network = nn.Sequential(*shared_layers)
        
        # 为每个时间槽创建独立的输出层（或共享）
        if use_shared_layers:
            # 所有时间槽共享一个输出层
            self.output_layer = nn.Linear(prev_dim, num_future_slots)
        else:
            # 每个时间槽有独立的输出层
            self.output_layers = nn.ModuleList([
                nn.Linear(prev_dim, 1) for _ in range(num_future_slots)
            ])
        
        # 为每个时间槽定义独立的损失函数
        self.loss_fns = nn.ModuleList([
            nn.BCEWithLogitsLoss(pos_weight=self.pos_weight) 
            for _ in range(num_future_slots)
        ])
        
        # 用于记录训练/验证指标
        self.training_step_outputs = []
        self.validation_step_outputs = []
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (batch_size, input_dim)
            
        Returns:
            logits: (batch_size, num_future_slots)
        """
        # 通过共享层提取特征
        features = self.shared_network(x)
        
        # 生成每个时间槽的预测
        if self.use_shared_layers:
            # 一次性输出所有时间槽的预测
            logits = self.output_layer(features)  # (batch, num_future_slots)
        else:
            # 分别计算每个时间槽的预测
            logits = torch.cat([
                layer(features) for layer in self.output_layers
            ], dim=1)  # (batch, num_future_slots)
        
        return logits
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        x, y = batch  # y: (batch, num_future_slots)
        logits = self(x)  # (batch, num_future_slots)
        
        # 计算每个时间槽的损失
        total_loss = 0
        for slot_idx in range(self.num_future_slots):
            slot_logits = logits[:, slot_idx]
            slot_labels = y[:, slot_idx]
            
            # 只对有效标签计算损失
            valid_mask = ~torch.isnan(slot_labels)
            if valid_mask.sum() > 0:
                loss = self.loss_fns[slot_idx](
                    slot_logits[valid_mask],
                    slot_labels[valid_mask]
                )
                total_loss += loss
        
        # 平均损失
        total_loss = total_loss / self.num_future_slots
        
        # 记录指标
        self.log('train_loss', total_loss, prog_bar=True, on_step=False, on_epoch=True)
        
        # 计算每个时间槽的准确率
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            self.training_step_outputs.append({
                'loss': total_loss.detach(),
                'preds': preds.detach(),
                'targets': y.detach()
            })
        
        return total_loss
    
    def on_train_epoch_end(self):
        """训练epoch结束时计算指标"""
        if len(self.training_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.training_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.training_step_outputs])
        
        # 计算每个时间槽的指标
        for slot_idx in range(self.num_future_slots):
            slot_preds = all_preds[:, slot_idx]
            slot_targets = all_targets[:, slot_idx]
            
            # 移除NaN
            valid_mask = ~torch.isnan(slot_targets)
            if valid_mask.sum() == 0:
                continue
            
            slot_preds = slot_preds[valid_mask].cpu().numpy()
            slot_targets = slot_targets[valid_mask].cpu().numpy()
            
            # 计算指标
            acc = accuracy_score(slot_targets, slot_preds)
            
            try:
                f1 = f1_score(slot_targets, slot_preds, zero_division=0)
            except:
                f1 = 0.0
            
            self.log(f'train_acc_slot{slot_idx+1}', acc)
            self.log(f'train_f1_slot{slot_idx+1}', f1)
        
        # 清空
        self.training_step_outputs.clear()
    
    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        x, y = batch
        logits = self(x)
        
        # 计算损失
        total_loss = 0
        for slot_idx in range(self.num_future_slots):
            slot_logits = logits[:, slot_idx]
            slot_labels = y[:, slot_idx]
            
            valid_mask = ~torch.isnan(slot_labels)
            if valid_mask.sum() > 0:
                loss = self.loss_fns[slot_idx](
                    slot_logits[valid_mask],
                    slot_labels[valid_mask]
                )
                total_loss += loss
        
        total_loss = total_loss / self.num_future_slots
        
        self.log('val_loss', total_loss, prog_bar=True, on_step=False, on_epoch=True)
        
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        self.validation_step_outputs.append({
            'loss': total_loss.detach(),
            'preds': preds.detach(),
            'targets': y.detach()
        })
        
        return total_loss
    
    def on_validation_epoch_end(self):
        """验证epoch结束时计算指标"""
        if len(self.validation_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])
        
        # 计算每个时间槽的指标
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
            
            # 记录每个时间槽的指标
            minutes = (slot_idx + 1) * 15
            self.log(f'val_acc_{minutes}min', acc, prog_bar=True)
            self.log(f'val_f1_{minutes}min', f1, prog_bar=True)
            self.log(f'val_prec_{minutes}min', prec)
            self.log(f'val_rec_{minutes}min', rec)
            
            avg_f1 += f1
        
        # 平均F1分数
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
            optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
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
