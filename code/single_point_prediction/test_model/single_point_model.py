"""
单点预测模型
使用简单的前馈神经网络进行二分类预测

与Transformer的区别：
- Transformer: 处理序列数据，捕捉时序依赖
- 单点模型: 处理单个样本，基于即时特征判断
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class SinglePointPredictor(pl.LightningModule):
    """
    单点预测模型 - 前馈神经网络
    """
    
    def __init__(
        self,
        input_dim,
        hidden_dims=[128, 64, 32],
        dropout=0.3,
        pos_weight=1.0,
        learning_rate=0.001,
        use_batch_norm=True,
        activation='relu'
    ):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            dropout: Dropout比例
            pos_weight: 正样本权重（处理类别不平衡）
            learning_rate: 学习率
            use_batch_norm: 是否使用Batch Normalization
            activation: 激活函数类型 ('relu', 'leaky_relu', 'elu')
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.learning_rate = learning_rate
        self.pos_weight = torch.tensor([pos_weight])
        
        # 选择激活函数
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'leaky_relu':
            act_fn = nn.LeakyReLU
        elif activation == 'elu':
            act_fn = nn.ELU
        else:
            raise ValueError(f"不支持的激活函数: {activation}")
        
        # 构建网络层
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            layers.append(act_fn())
            layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        # 损失函数
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        
        # 用于记录训练/验证指标
        self.training_step_outputs = []
        self.validation_step_outputs = []
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (batch_size, input_dim)
            
        Returns:
            logits: (batch_size, 1)
        """
        return self.network(x)
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        x, y = batch
        logits = self(x)
        
        # 确保维度匹配
        logits = logits.squeeze(-1)
        
        loss = self.loss_fn(logits, y)
        
        # 计算预测
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        # 记录指标
        self.log('train_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        
        # 保存用于epoch结束时计算指标
        self.training_step_outputs.append({
            'loss': loss.detach(),
            'preds': preds.detach(),
            'targets': y.detach()
        })
        
        return loss
    
    def on_train_epoch_end(self):
        """训练epoch结束时计算指标"""
        if len(self.training_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.training_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.training_step_outputs])
        
        # 转换为numpy
        preds_np = all_preds.cpu().numpy()
        targets_np = all_targets.cpu().numpy()
        
        # 计算指标
        acc = accuracy_score(targets_np, preds_np)
        
        try:
            prec = precision_score(targets_np, preds_np, zero_division=0)
            rec = recall_score(targets_np, preds_np, zero_division=0)
            f1 = f1_score(targets_np, preds_np, zero_division=0)
        except:
            prec = rec = f1 = 0.0
        
        self.log('train_accuracy', acc, prog_bar=True)
        self.log('train_precision', prec)
        self.log('train_recall', rec)
        self.log('train_f1', f1)
        
        # 清空
        self.training_step_outputs.clear()
    
    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        x, y = batch
        logits = self(x)
        
        logits = logits.squeeze(-1)
        
        loss = self.loss_fn(logits, y)
        
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        
        self.validation_step_outputs.append({
            'loss': loss.detach(),
            'preds': preds.detach(),
            'targets': y.detach()
        })
        
        return loss
    
    def on_validation_epoch_end(self):
        """验证epoch结束时计算指标"""
        if len(self.validation_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])
        
        preds_np = all_preds.cpu().numpy()
        targets_np = all_targets.cpu().numpy()
        
        acc = accuracy_score(targets_np, preds_np)
        
        try:
            prec = precision_score(targets_np, preds_np, zero_division=0)
            rec = recall_score(targets_np, preds_np, zero_division=0)
            f1 = f1_score(targets_np, preds_np, zero_division=0)
        except:
            prec = rec = f1 = 0.0
        
        self.log('val_accuracy', acc, prog_bar=True)
        self.log('val_precision', prec)
        self.log('val_recall', rec)
        self.log('val_f1', f1, prog_bar=True)
        
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        """配置优化器"""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        # 学习率调度器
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
        return probs.squeeze(-1), y


class SimpleLogisticRegression(pl.LightningModule):
    """
    简单的逻辑回归模型（作为baseline）
    """
    
    def __init__(self, input_dim, pos_weight=1.0, learning_rate=0.001):
        super().__init__()
        self.save_hyperparameters()
        
        self.learning_rate = learning_rate
        self.pos_weight = torch.tensor([pos_weight])
        
        # 单层线性模型
        self.linear = nn.Linear(input_dim, 1)
        
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        
        self.training_step_outputs = []
        self.validation_step_outputs = []
    
    def forward(self, x):
        return self.linear(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x).squeeze(-1)
        loss = self.loss_fn(logits, y)
        
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        self.log('train_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        
        self.training_step_outputs.append({
            'preds': preds.detach(),
            'targets': y.detach()
        })
        
        return loss
    
    def on_train_epoch_end(self):
        if len(self.training_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.training_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.training_step_outputs])
        
        acc = accuracy_score(all_targets.cpu().numpy(), all_preds.cpu().numpy())
        self.log('train_accuracy', acc, prog_bar=True)
        
        self.training_step_outputs.clear()
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x).squeeze(-1)
        loss = self.loss_fn(logits, y)
        
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        
        self.validation_step_outputs.append({
            'preds': preds.detach(),
            'targets': y.detach()
        })
        
        return loss
    
    def on_validation_epoch_end(self):
        if len(self.validation_step_outputs) == 0:
            return
        
        all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])
        
        acc = accuracy_score(all_targets.cpu().numpy(), all_preds.cpu().numpy())
        try:
            f1 = f1_score(all_targets.cpu().numpy(), all_preds.cpu().numpy(), zero_division=0)
        except:
            f1 = 0.0
        
        self.log('val_accuracy', acc, prog_bar=True)
        self.log('val_f1', f1, prog_bar=True)
        
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=0.01)
