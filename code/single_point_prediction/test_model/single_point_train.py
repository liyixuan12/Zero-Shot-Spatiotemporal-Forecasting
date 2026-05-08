"""
单点预测训练脚本
训练基于单个时间点特征的在场预测模型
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

from single_point_prediction.single_point_model import SinglePointPredictor, SimpleLogisticRegression
from single_point_prediction.single_point_data_procurer import single_point_data_procurer


def get_feature_config(experiment_id):
    """
    根据实验ID获取特征配置
    
    实验设计：
    - Exp 0: 仅时间特征（基线）
    - Exp 1: 时间 + 距离
    - Exp 2: 时间 + 距离 + GPS
    - Exp 3: 时间 + 距离 + GPS + momentum（完整配置）
    - Exp 4: 完整配置 - GPS
    - Exp 5: 完整配置 - 时间上下文
    """
    configs = {
        0: {  # 时间基线
            "use_long": False,
            "use_lat": False,
            "use_distance": False,
            "use_minute": True,
            "use_hour": False,
            "use_momentum": False,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        },
        1: {  # + 距离
            "use_long": False,
            "use_lat": False,
            "use_distance": True,
            "use_minute": True,
            "use_hour": False,
            "use_momentum": False,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        },
        2: {  # + GPS
            "use_long": True,
            "use_lat": True,
            "use_distance": True,
            "use_minute": True,
            "use_hour": False,
            "use_momentum": False,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        },
        3: {  # 完整配置
            "use_long": True,
            "use_lat": True,
            "use_distance": True,
            "use_minute": True,
            "use_hour": False,
            "use_momentum": True,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        },
        4: {  # 完整 - GPS
            "use_long": False,
            "use_lat": False,
            "use_distance": True,
            "use_minute": True,
            "use_hour": False,
            "use_momentum": True,
            "use_bearing": False,
            "use_is_holiday": True,
            "use_weak_day": True,
            "use_timeslot": True,
        },
        5: {  # 完整 - 时间上下文
            "use_long": True,
            "use_lat": True,
            "use_distance": True,
            "use_minute": True,
            "use_hour": False,
            "use_momentum": True,
            "use_bearing": False,
            "use_is_holiday": False,
            "use_weak_day": False,
            "use_timeslot": True,
        },
    }
    
    return configs.get(experiment_id, configs[3])  # 默认使用完整配置


def main():
    parser = argparse.ArgumentParser(description='单点预测模型训练')
    
    # 数据参数
    parser.add_argument('--data_file', type=str, 
                       default='data/local_data/storage/imputed_54users_filtered.json',
                       help='数据文件路径')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='训练集比例')
    
    # 实验配置
    parser.add_argument('--experiment_id', type=int, default=3,
                       help='实验ID (0-5), 控制使用的特征组合')
    parser.add_argument('--model_type', type=str, default='mlp',
                       choices=['mlp', 'logistic'],
                       help='模型类型: mlp (多层感知机) 或 logistic (逻辑回归)')
    
    # 模型参数
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128, 64, 32],
                       help='隐藏层维度列表')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout比例')
    parser.add_argument('--activation', type=str, default='relu',
                       choices=['relu', 'leaky_relu', 'elu'],
                       help='激活函数')
    parser.add_argument('--use_batch_norm', action='store_true', default=True,
                       help='是否使用Batch Normalization')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=512,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--pos_weight', type=float, default=2.0,
                       help='正样本权重（处理类别不平衡）')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping的patience')
    
    # 其他参数
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载的worker数量')
    parser.add_argument('--accelerator', type=str, default='auto',
                       help='加速器类型 (auto, cpu, gpu)')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    pl.seed_everything(args.seed)
    
    # 获取特征配置
    features_config = get_feature_config(args.experiment_id)
    print(f"\n{'='*80}")
    print(f"实验 {args.experiment_id}: 单点预测训练")
    print(f"{'='*80}")
    print(f"特征配置: {json.dumps(features_config, indent=2)}")
    print(f"模型类型: {args.model_type}")
    print(f"{'='*80}\n")
    
    # 设置环境变量
    os.environ["SINGLE_POINT_FEATURES"] = json.dumps(features_config)
    
    # 加载数据
    print("正在加载数据...")
    data_procurer = single_point_data_procurer()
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
    
    print(f"\n训练样本数: {len(train_dataset_combined)}")
    print(f"验证样本数: {len(val_dataset_combined) if val_dataset_combined else 0}")
    
    # 获取输入维度
    sample_x, _ = train_dataset_combined[0]
    input_dim = sample_x.shape[0]
    print(f"输入特征维度: {input_dim}")
    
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
    if args.model_type == 'mlp':
        model = SinglePointPredictor(
            input_dim=input_dim,
            hidden_dims=args.hidden_dims,
            dropout=args.dropout,
            pos_weight=args.pos_weight,
            learning_rate=args.learning_rate,
            use_batch_norm=args.use_batch_norm,
            activation=args.activation
        )
        print(f"模型结构: MLP {input_dim} -> {' -> '.join(map(str, args.hidden_dims))} -> 1")
    else:
        model = SimpleLogisticRegression(
            input_dim=input_dim,
            pos_weight=args.pos_weight,
            learning_rate=args.learning_rate
        )
        print(f"模型结构: Logistic Regression {input_dim} -> 1")
    
    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"exp{args.experiment_id}_{args.model_type}_{timestamp}"
    result_dir = os.path.join(project_root, "single_point_prediction", "results", exp_name)
    os.makedirs(result_dir, exist_ok=True)
    
    # 保存配置
    config_path = os.path.join(result_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump({
            'experiment_id': args.experiment_id,
            'features_config': features_config,
            'model_type': args.model_type,
            'model_params': {
                'hidden_dims': args.hidden_dims if args.model_type == 'mlp' else None,
                'dropout': args.dropout if args.model_type == 'mlp' else None,
                'activation': args.activation if args.model_type == 'mlp' else None,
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
            }
        }, f, indent=2)
    
    print(f"配置已保存到: {config_path}")
    
    # 设置回调
    callbacks = [
        ModelCheckpoint(
            dirpath=result_dir,
            filename='best_model',
            monitor='val_f1' if val_loader else 'train_accuracy',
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
    logger = CSVLogger(
        save_dir=result_dir,
        name='logs'
    )
    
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
    print(f"\n开始训练...")
    print(f"结果目录: {result_dir}\n")
    
    trainer.fit(model, train_loader, val_loader)
    
    # 训练完成
    print(f"\n{'='*80}")
    print("训练完成！")
    print(f"{'='*80}")
    print(f"最佳模型保存在: {result_dir}/best_model.ckpt")
    print(f"训练日志保存在: {result_dir}/logs")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
