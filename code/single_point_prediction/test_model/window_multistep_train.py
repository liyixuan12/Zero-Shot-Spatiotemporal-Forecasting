"""
窗口多步预测训练脚本
使用历史窗口数据预测未来多个时间槽的在场状态

支持:
- 不同的历史窗口大小（4, 8, 12, 16 slots）
- 不同的模型架构（MLP, LSTM, GRU, CNN）
- 预测未来1-4个时间槽（15min-60min）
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

from single_point_prediction.window_multistep_model import WindowMultistepPredictor
from single_point_prediction.window_multistep_data_procurer import window_multistep_data_procurer


def get_feature_config():
    """获取默认特征配置"""
    return {
        "use_long": True,
        "use_lat": True,
        "use_distance": True,
        "use_minute": True,
        "use_momentum": False,
        "use_bearing": False,
        "use_is_holiday": True,
        "use_weak_day": True,
        "use_timeslot": True,
    }


def main():
    parser = argparse.ArgumentParser(description='窗口多步预测模型训练')
    
    # 数据参数
    parser.add_argument('--data_file', type=str, 
                       default='data/local_data/storage/imputed_54users_filtered.json',
                       help='数据文件路径')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='训练集比例')
    
    # 窗口和预测配置
    parser.add_argument('--window_size', type=int, default=8,
                       help='历史窗口大小（时间槽数量，8=2小时）')
    parser.add_argument('--num_future_slots', type=int, default=4,
                       help='预测未来的时间槽数量（4=1小时）')
    
    # 模型配置
    parser.add_argument('--model_type', type=str, default='lstm',
                       choices=['mlp', 'lstm', 'gru', 'cnn'],
                       help='模型类型')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128, 64],
                       help='全连接层维度')
    parser.add_argument('--lstm_hidden', type=int, default=64,
                       help='LSTM/GRU隐藏层维度')
    parser.add_argument('--lstm_layers', type=int, default=2,
                       help='LSTM/GRU层数')
    parser.add_argument('--bidirectional', action='store_true', default=True,
                       help='LSTM/GRU是否使用双向')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout比例')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--pos_weight', type=float, default=2.0,
                       help='正样本权重')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping的patience')
    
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
    
    # 获取特征配置
    features_config = get_feature_config()
    
    print(f"\n{'='*80}")
    print(f"窗口多步预测训练")
    print(f"{'='*80}")
    print(f"\n配置:")
    print(f"  历史窗口: {args.window_size} slots ({args.window_size * 15} 分钟)")
    print(f"  预测目标: {args.num_future_slots} slots ({args.num_future_slots * 15} 分钟)")
    print(f"  模型类型: {args.model_type.upper()}")
    
    if args.model_type in ['lstm', 'gru']:
        print(f"  LSTM/GRU隐藏层: {args.lstm_hidden}")
        print(f"  LSTM/GRU层数: {args.lstm_layers}")
        print(f"  双向: {args.bidirectional}")
    
    print(f"  全连接层: {args.hidden_dims}")
    print(f"\n预测时间点:")
    for i in range(args.num_future_slots):
        print(f"  - +{(i+1)*15}分钟")
    print(f"{'='*80}\n")
    
    # 设置环境变量
    os.environ["WINDOW_MULTISTEP_FEATURES"] = json.dumps(features_config)
    os.environ["WINDOW_SIZE"] = str(args.window_size)
    os.environ["NUM_FUTURE_SLOTS"] = str(args.num_future_slots)
    
    # 加载数据
    print("正在加载数据...")
    data_procurer = window_multistep_data_procurer()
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
    
    # 获取输入维度
    sample_x, _ = train_dataset_combined[0]
    window_size_actual = sample_x.shape[0]
    input_dim = sample_x.shape[1]
    
    print(f"\n输入形状: ({window_size_actual}, {input_dim})")
    print(f"  = {window_size_actual} 时间槽 × {input_dim} 特征")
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
    print(f"\n创建模型...")
    model = WindowMultistepPredictor(
        input_dim=input_dim,
        window_size=window_size_actual,
        num_future_slots=args.num_future_slots,
        model_type=args.model_type,
        hidden_dims=args.hidden_dims,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
        pos_weight=args.pos_weight,
        learning_rate=args.learning_rate,
        bidirectional=args.bidirectional
    )
    
    if args.model_type == 'mlp':
        print(f"模型: MLP (展平窗口)")
        print(f"  输入: {window_size_actual * input_dim} -> {' -> '.join(map(str, args.hidden_dims))} -> {args.num_future_slots}")
    elif args.model_type in ['lstm', 'gru']:
        direction = "双向" if args.bidirectional else "单向"
        lstm_out = args.lstm_hidden * 2 if args.bidirectional else args.lstm_hidden
        print(f"模型: {args.model_type.upper()} ({direction})")
        print(f"  序列: ({window_size_actual}, {input_dim}) -> {args.model_type.upper()}({args.lstm_hidden}×{args.lstm_layers}) -> {lstm_out}")
        print(f"  全连接: {lstm_out} -> {' -> '.join(map(str, args.hidden_dims))} -> {args.num_future_slots}")
    elif args.model_type == 'cnn':
        print(f"模型: 1D-CNN")
        print(f"  卷积: ({input_dim}, {window_size_actual}) -> Conv1D -> 全连接 -> {args.num_future_slots}")
    
    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"window{args.window_size}_{args.model_type}_future{args.num_future_slots}_{timestamp}"
    result_dir = os.path.join(project_root, "single_point_prediction", "results", exp_name)
    os.makedirs(result_dir, exist_ok=True)
    
    # 保存配置
    config_path = os.path.join(result_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump({
            'window_size': args.window_size,
            'window_minutes': args.window_size * 15,
            'num_future_slots': args.num_future_slots,
            'prediction_minutes': [15 * (i+1) for i in range(args.num_future_slots)],
            'model_type': args.model_type,
            'features_config': features_config,
            'model_params': {
                'hidden_dims': args.hidden_dims,
                'lstm_hidden': args.lstm_hidden,
                'lstm_layers': args.lstm_layers,
                'bidirectional': args.bidirectional,
                'dropout': args.dropout,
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
                'input_shape': [window_size_actual, input_dim],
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
        enable_progress_bar=True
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
    print(f"\n结果摘要:")
    print(f"  历史窗口: {args.window_size} slots ({args.window_size * 15}分钟)")
    print(f"  模型类型: {args.model_type.upper()}")
    print(f"  预测时间点:")
    for i in range(args.num_future_slots):
        print(f"    - +{(i+1)*15}分钟")
    print(f"\n最佳模型: {result_dir}/best_model.ckpt")
    print(f"训练日志: {result_dir}/logs")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
