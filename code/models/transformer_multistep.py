"""
Transformer多步预测模型
基于主模型 Transformer_V2_regressive 的架构，专门用于多步预测

特点:
1. 复用主模型的Time2Vec位置编码
2. 使用PyTorch Transformer架构
3. 输入: 历史窗口数据
4. 输出: 未来多个时间槽的在场预测

与主模型的区别:
- 主模型: 用于序列到序列预测（16天→1天）
- 本模型: 用于窗口到多点预测（N个槽→M个槽）
"""

import math
import torch
import torch.nn as nn
import pytorch_lightning as pl
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 复用主模型的组件
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.internal.Time2Vec import Time2Vec


class TransformerMultistepPredictor(pl.LightningModule):
    """
    基于Transformer的多步预测模型
    
    输入: 历史窗口 (batch, window_size, features)
    输出: 未来预测 (batch, num_future_slots)
    """
    
    def __init__(
        self,
        # 特征维度
        future_unknown_feature_count=4,  # x_traj特征数: long, lat, dist, minute
        future_known_covariate_feature_count=10,  # x_additional特征数: holiday(2) + weekday(7) + timeslot(1)
        
        # 窗口和预测配置
        window_size=8,
        num_future_slots=4,
        
        # Transformer配置
        hidden_dim=32,
        transformer_head_count=4,
        transformer_layer_count=4,
        transformer_linear_dim=256,
        transformer_dropout=0.1,
        transformer_activation="relu",
        
        # 位置编码
        positional_encoding="time2vec",  # "time2vec", "linear", "none"
        
        # 分类层
        classification_layers=2,
        
        # 训练配置
        pos_weight=1.0,
        learning_rate=0.001,
        use_lr_scheduler=True,
        
        # 预测模式
        prediction_mode="direct"  # "direct": 直接预测所有槽, "autoregressive": 自回归
    ):
        """
        初始化Transformer多步预测模型
        
        Args:
            future_unknown_feature_count: 未来未知特征数量（如GPS、距离、分钟）
            future_known_covariate_feature_count: 未来已知协变量数量（如假日、星期）
            window_size: 历史窗口大小（时间槽数量）
            num_future_slots: 预测的未来时间槽数量
            hidden_dim: Transformer隐藏层维度
            transformer_head_count: 多头注意力的头数
            transformer_layer_count: Transformer层数
            transformer_linear_dim: Transformer前馈网络维度
            transformer_dropout: Dropout比例
            positional_encoding: 位置编码类型
            classification_layers: 分类层数量
            pos_weight: 正样本权重
            learning_rate: 学习率
            prediction_mode: 预测模式
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.window_size = window_size
        self.num_future_slots = num_future_slots
        self.positional_encoding = positional_encoding
        self.prediction_mode = prediction_mode
        self.learning_rate = learning_rate
        self.use_lr_scheduler = use_lr_scheduler
        self.pos_weight = torch.tensor([pos_weight])
        
        # 计算输入维度
        total_feature_count = future_unknown_feature_count + future_known_covariate_feature_count
        
        # Transformer输入维度
        transformer_input_dims = hidden_dim * 2
        
        # 位置编码
        if positional_encoding == "time2vec":
            # 使用Time2Vec（与主模型相同）
            self.time2vec = Time2Vec(future_unknown_feature_count, hidden_dim)
            self.covariates_embedding = nn.Linear(future_known_covariate_feature_count, hidden_dim * 2)
        elif positional_encoding == "linear":
            self.input_encoding = nn.Sequential(
                nn.Linear(total_feature_count, hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, hidden_dim * 2)
            )
        elif positional_encoding == "none":
            self.input_projection = nn.Linear(total_feature_count, transformer_input_dims)
        else:
            raise ValueError(f"不支持的位置编码: {positional_encoding}")
        
        # 添加可学习的位置编码
        self.position_embedding = nn.Parameter(
            torch.randn(1, window_size + num_future_slots, transformer_input_dims) * 0.02
        )
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_input_dims,
            nhead=transformer_head_count,
            dim_feedforward=transformer_linear_dim,
            dropout=transformer_dropout,
            activation=transformer_activation,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layer_count
        )
        
        # 未来时间槽的查询嵌入（用于预测）
        self.future_query = nn.Parameter(
            torch.randn(1, num_future_slots, transformer_input_dims) * 0.02
        )
        
        # 分类头
        classification_layers_list = []
        prev_dim = transformer_input_dims
        
        for i in range(classification_layers - 1):
            classification_layers_list.extend([
                nn.Linear(prev_dim, prev_dim),
                nn.ReLU(),
                nn.Dropout(transformer_dropout)
            ])
        
        classification_layers_list.append(nn.Linear(prev_dim, 1))
        self.classification_head = nn.Sequential(*classification_layers_list)
        
        # 损失函数
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        
        # 记录训练指标
        self.training_step_outputs = []
        self.validation_step_outputs = []
    
    def encode_position(self, x_traj, x_additional):
        """
        位置编码（与主模型类似）
        
        Args:
            x_traj: 轨迹特征 (batch, seq_len, traj_features)
            x_additional: 额外特征 (batch, seq_len, additional_features)
            
        Returns:
            encoded: (batch, seq_len, hidden_dim * 2)
        """
        if self.positional_encoding == "time2vec":
            # Time2Vec编码轨迹特征
            time2vec_out = self.time2vec(x_traj)  # (batch, seq, hidden*2)
            # 线性编码额外特征
            cov_out = self.covariates_embedding(x_additional)  # (batch, seq, hidden*2)
            # 合并
            encoded = time2vec_out + cov_out
        elif self.positional_encoding == "linear":
            # 合并所有特征后编码
            x_combined = torch.cat([x_traj, x_additional], dim=-1)
            encoded = self.input_encoding(x_combined)
        elif self.positional_encoding == "none":
            x_combined = torch.cat([x_traj, x_additional], dim=-1)
            encoded = self.input_projection(x_combined)
        
        return encoded
    
    def forward(self, x_traj, x_additional=None):
        """
        前向传播
        
        Args:
            x_traj: 轨迹特征 (batch, window_size, traj_features) 或
                    组合特征 (batch, window_size, all_features) 如果x_additional=None
            x_additional: 额外特征 (batch, window_size, additional_features)
            
        Returns:
            logits: (batch, num_future_slots)
        """
        batch_size = x_traj.size(0)
        
        # 位置编码
        if x_additional is not None:
            encoded = self.encode_position(x_traj, x_additional)
        else:
            # 如果没有分开的特征，假设x_traj包含所有特征
            # 简单的线性投影
            if self.positional_encoding == "none":
                encoded = self.input_projection(x_traj)
            else:
                # 需要分割特征
                raise ValueError("需要提供x_additional或使用positional_encoding='none'")
        
        # 添加位置编码
        seq_len = encoded.size(1)
        encoded = encoded + self.position_embedding[:, :seq_len, :]
        
        # 准备未来查询
        future_queries = self.future_query.expand(batch_size, -1, -1)
        
        # 拼接历史和未来查询
        transformer_input = torch.cat([encoded, future_queries], dim=1)
        
        # 生成注意力掩码（未来查询只能看到历史，不能看到其他未来）
        total_len = seq_len + self.num_future_slots
        mask = self._generate_causal_mask(total_len, seq_len)
        mask = mask.to(x_traj.device)
        
        # Transformer编码
        transformer_output = self.transformer_encoder(transformer_input, mask=mask)
        
        # 提取未来预测部分
        future_output = transformer_output[:, -self.num_future_slots:, :]
        
        # 分类
        logits = self.classification_head(future_output).squeeze(-1)  # (batch, num_future_slots)
        
        return logits
    
    def _generate_causal_mask(self, total_len, history_len):
        """
        生成因果掩码
        - 历史token可以看到之前的所有历史
        - 未来token可以看到所有历史，但不能看到其他未来
        """
        mask = torch.zeros(total_len, total_len)
        
        # 历史部分的因果掩码（下三角）
        for i in range(history_len):
            mask[i, i+1:] = float('-inf')
        
        # 未来部分可以看到所有历史，但不能看到其他未来
        for i in range(history_len, total_len):
            mask[i, history_len:] = float('-inf')  # 不能看到未来
            mask[i, i] = 0  # 但可以看到自己
        
        return mask
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        x_traj, x_additional, y = batch
        
        logits = self(x_traj, x_additional)
        
        # 计算损失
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
        x_traj, x_additional, y = batch
        
        logits = self(x_traj, x_additional)
        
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
        
        if self.use_lr_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=10,
                T_mult=2,
                eta_min=1e-6
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch'
                }
            }
        
        return optimizer
    
    def predict_step(self, batch, batch_idx):
        """预测步骤"""
        x_traj, x_additional, y = batch
        logits = self(x_traj, x_additional)
        probs = torch.sigmoid(logits)
        return probs, y
