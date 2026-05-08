"""
Transformer多步预测训练脚本
使用基于主模型架构的Transformer进行多步预测

特点:
1. 复用主模型的Time2Vec位置编码
2. 使用Transformer Encoder架构
3. 支持历史窗口输入
4. 预测未来多个时间槽
"""

import os
import sys
import json
import argparse
import torch
import pytorch_lightning as pl
from datetime import datetime
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, ConcatDataset

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.transformer_multistep import TransformerMultistepPredictor
from single_point_prediction.transformer_multistep_data_procurer import transformer_multistep_data_procurer


def main():
    parser = argparse.ArgumentParser(description='Transformer多步预测训练')
    
    # 数据参数
    parser.add_argument('--data_file', type=str, 
                       default='data/local_data/storage/imputed_54users_filtered.json',
                       help='数据文件路径')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='训练集比例')
    
    # 窗口和预测配置
    parser.add_argument('--window_size', type=int, default=8,
                       help='历史窗口大小（时间槽数量）')
    parser.add_argument('--num_future_slots', type=int, default=4,
                       help='预测未来的时间槽数量')
    
    # Transformer配置
    parser.add_argument('--hidden_dim', type=int, default=32,
                       help='Transformer隐藏维度')
    parser.add_argument('--transformer_heads', type=int, default=4,
                       help='多头注意力的头数')
    parser.add_argument('--transformer_layers', type=int, default=4,
                       help='Transformer层数')
    parser.add_argument('--transformer_ff_dim', type=int, default=256,
                       help='前馈网络维度')
    parser.add_argument('--transformer_dropout', type=float, default=0.1,
                       help='Transformer Dropout')
    
    # 位置编码
    parser.add_argument('--positional_encoding', type=str, default='time2vec',
                       choices=['time2vec', 'linear', 'none'],
                       help='位置编码类型')
    
    # 特征配置
    parser.add_argument('--use_momentum', action='store_true',
                       help='是否使用动量特征')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=0.0005,
                       help='学习率')
    parser.add_argument('--pos_weight', type=float, default=2.0,
                       help='正样本权重')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping的patience')
    parser.add_argument('--use_lr_scheduler', action='store_true', default=True,
                       help='是否使用学习率调度器')
    
    # 其他参数
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载的worker数量')
    parser.add_argument('--accelerator', type=str, default='auto',
                       help='加速器类型')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    pl.seed_everything(args.seed)
    
    print(f"\n{'='*80}")
    print(f"Transformer多步预测训练")
    print(f"{'='*80}")
    print(f"\n配置:")
    print(f"  历史窗口: {args.window_size} slots ({args.window_size * 15} 分钟)")
    print(f"  预测目标: {args.num_future_slots} slots ({args.num_future_slots * 15} 分钟)")
    print(f"\nTransformer配置:")
    print(f"  隐藏维度: {args.hidden_dim}")
    print(f"  注意力头数: {args.transformer_heads}")
    print(f"  层数: {args.transformer_layers}")
    print(f"  前馈维度: {args.transformer_ff_dim}")
    print(f"  位置编码: {args.positional_encoding}")
    print(f"  Dropout: {args.transformer_dropout}")
    print(f"\n预测时间点:")
    for i in range(args.num_future_slots):
        print(f"  - +{(i+1)*15}分钟")
    print(f"{'='*80}\n")
    
    # 设置环境变量
    os.environ["TRANSFORMER_WINDOW_SIZE"] = str(args.window_size)
    os.environ["TRANSFORMER_NUM_FUTURE_SLOTS"] = str(args.num_future_slots)
    os.environ["TRANSFORMER_USE_MOMENTUM"] = str(args.use_momentum).lower()
    
    # 加载数据
    print("正在加载数据...")
    data_procurer = transformer_multistep_data_procurer()
    data_procurer.load(args.data_file)
    
    all_datasets = data_procurer.process(split=args.train_split)
    
    # 合并所有用户的数据
    train_datasets = []
    val_datasets = []
    
    for user_datasets in all_datasets:
        train_dataset, val_dataset = user_datasets
        if len(train_dataset) > 0:
            train_datasets.append(train_dataset)
        if len(val_dataset) > 0:
            val_datasets.append(val_dataset)
    
    if len(train_datasets) == 0:
        raise ValueError("没有有效的训练数据！")
    
    # 合并数据集
    train_dataset_combined = ConcatDataset(train_datasets)
    val_dataset_combined = ConcatDataset(val_datasets) if len(val_datasets) > 0 else None
    
    print(f"\n总训练样本数: {len(train_dataset_combined)}")
    print(f"总验证样本数: {len(val_dataset_combined) if val_dataset_combined else 0}")
    
    # 获取特征维度
    sample_x_traj, sample_x_add, _ = train_dataset_combined[0]
    traj_features = sample_x_traj.shape[-1]
    additional_features = sample_x_add.shape[-1]
    
    print(f"\n输入形状:")
    print(f"  x_traj: ({args.window_size}, {traj_features})")
    print(f"  x_additional: ({args.window_size}, {additional_features})")
    print(f"输出维度: {args.num_future_slots}")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset_combined,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    val_loader = None
    if val_dataset_combined:
        val_loader = DataLoader(
            val_dataset_combined,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            persistent_workers=True if args.num_workers > 0 else False
        )
    
    # 创建模型
    print(f"\n创建Transformer模型...")
    model = TransformerMultistepPredictor(
        future_unknown_feature_count=traj_features,
        future_known_covariate_feature_count=additional_features,
        window_size=args.window_size,
        num_future_slots=args.num_future_slots,
        hidden_dim=args.hidden_dim,
        transformer_head_count=args.transformer_heads,
        transformer_layer_count=args.transformer_layers,
        transformer_linear_dim=args.transformer_ff_dim,
        transformer_dropout=args.transformer_dropout,
        positional_encoding=args.positional_encoding,
        pos_weight=args.pos_weight,
        learning_rate=args.learning_rate,
        use_lr_scheduler=args.use_lr_scheduler
    )
    
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数:")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    
    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"transformer_w{args.window_size}_f{args.num_future_slots}_{timestamp}"
    result_dir = os.path.join(project_root, "single_point_prediction", "results", exp_name)
    os.makedirs(result_dir, exist_ok=True)
    
    # 保存配置
    config_path = os.path.join(result_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump({
            'model_type': 'transformer',
            'window_size': args.window_size,
            'window_minutes': args.window_size * 15,
            'num_future_slots': args.num_future_slots,
            'prediction_minutes': [15 * (i+1) for i in range(args.num_future_slots)],
            'transformer_config': {
                'hidden_dim': args.hidden_dim,
                'heads': args.transformer_heads,
                'layers': args.transformer_layers,
                'ff_dim': args.transformer_ff_dim,
                'dropout': args.transformer_dropout,
                'positional_encoding': args.positional_encoding,
            },
            'feature_dims': {
                'traj_features': traj_features,
                'additional_features': additional_features,
            },
            'training_params': {
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'learning_rate': args.learning_rate,
                'pos_weight': args.pos_weight,
            },
            'data_params': {
                'train_split': args.train_split,
                'train_samples': len(train_dataset_combined),
                'val_samples': len(val_dataset_combined) if val_dataset_combined else 0,
            },
            'model_params': {
                'total_params': total_params,
                'trainable_params': trainable_params,
            }
        }, f, indent=2)
    
    print(f"\n配置已保存到: {config_path}")
    
    # 设置回调
    callbacks = [
        ModelCheckpoint(
            dirpath=result_dir,
            filename='best_model',
            monitor='val_f1_avg' if val_loader else 'train_f1_15min',
            mode='max',
            save_top_k=1,
            verbose=True
        ),
        ModelCheckpoint(
            dirpath=result_dir,
            filename='last_model',
            save_last=True
        ),
        LearningRateMonitor(logging_interval='epoch')
    ]
    
    if val_loader and args.patience > 0:
        callbacks.append(
            EarlyStopping(
                monitor='val_loss',
                patience=args.patience,
                mode='min',
                verbose=True
            )
        )
    
    # 设置logger
    logger = CSVLogger(save_dir=result_dir, name='logs')
    
    # 创建trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        callbacks=callbacks,
        logger=logger,
        deterministic=True,
        log_every_n_steps=10,
        enable_progress_bar=True,
        gradient_clip_val=1.0  # 梯度裁剪
    )
    
    # 训练模型
    print(f"\n{'='*80}")
    print(f"开始训练...")
    print(f"结果目录: {result_dir}")
    print(f"{'='*80}\n")
    
    trainer.fit(model, train_loader, val_loader)
    
    # 训练完成
    print(f"\n{'='*80}")
    print("训练完成！")
    print(f"{'='*80}")
    print(f"\n模型架构: Transformer (基于主模型)")
    print(f"  位置编码: {args.positional_encoding}")
    print(f"  隐藏维度: {args.hidden_dim}")
    print(f"  层数: {args.transformer_layers}")
    print(f"\n结果摘要:")
    print(f"  历史窗口: {args.window_size} slots ({args.window_size * 15}分钟)")
    print(f"  预测时间点:")
    for i in range(args.num_future_slots):
        print(f"    - +{(i+1)*15}分钟")
    print(f"\n最佳模型: {result_dir}/best_model.ckpt")
    print(f"训练日志: {result_dir}/logs")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
