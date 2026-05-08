"""
单点预测评估脚本
评估训练好的单点预测模型性能
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from single_point_prediction.single_point_model import SinglePointPredictor, SimpleLogisticRegression
from single_point_prediction.single_point_data_procurer import single_point_data_procurer


def evaluate_model(model, data_loader, device='cpu'):
    """
    评估模型性能
    
    Returns:
        dict: 包含各种评估指标的字典
    """
    model.eval()
    model.to(device)
    
    all_preds = []
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for batch in data_loader:
            x, y = batch
            x = x.to(device)
            y = y.to(device)
            
            logits = model(x).squeeze(-1)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    
    # 计算各种指标
    metrics = {
        'accuracy': accuracy_score(all_targets, all_preds),
        'precision': precision_score(all_targets, all_preds, zero_division=0),
        'recall': recall_score(all_targets, all_preds, zero_division=0),
        'f1_score': f1_score(all_targets, all_preds, zero_division=0),
        'confusion_matrix': confusion_matrix(all_targets, all_preds),
        'total_samples': len(all_targets),
        'positive_samples': int(np.sum(all_targets)),
        'negative_samples': int(len(all_targets) - np.sum(all_targets)),
    }
    
    # 计算AUC（如果有足够的正负样本）
    if len(np.unique(all_targets)) > 1:
        metrics['auc'] = roc_auc_score(all_targets, all_probs)
        metrics['roc_curve'] = roc_curve(all_targets, all_probs)
    else:
        metrics['auc'] = None
        metrics['roc_curve'] = None
    
    # 分类报告
    metrics['classification_report'] = classification_report(
        all_targets, all_preds, 
        target_names=['Not Present', 'Present'],
        zero_division=0
    )
    
    return metrics, all_probs, all_targets


def plot_roc_curve(fpr, tpr, auc, save_path):
    """绘制ROC曲线"""
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC曲线已保存到: {save_path}")


def plot_confusion_matrix(cm, save_path):
    """绘制混淆矩阵"""
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    classes = ['Not Present', 'Present']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    # 添加数值标注
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"混淆矩阵已保存到: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='单点预测模型评估')
    
    # 模型参数
    parser.add_argument('--model_path', type=str, required=True,
                       help='模型checkpoint路径')
    parser.add_argument('--config_path', type=str, default=None,
                       help='配置文件路径（如果不指定，会尝试从model_path所在目录加载）')
    
    # 数据参数
    parser.add_argument('--data_file', type=str, 
                       default='data/local_data/storage/imputed_54users_filtered.json',
                       help='数据文件路径')
    parser.add_argument('--eval_split', type=str, default='validation',
                       choices=['train', 'validation', 'both'],
                       help='评估哪个数据集')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='训练集比例（应与训练时一致）')
    
    # 其他参数
    parser.add_argument('--batch_size', type=int, default=512,
                       help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载的worker数量')
    parser.add_argument('--device', type=str, default='auto',
                       help='设备 (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    # 确定设备
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"使用设备: {device}")
    
    # 加载配置
    if args.config_path is None:
        # 尝试从模型路径所在目录加载配置
        model_dir = os.path.dirname(args.model_path)
        args.config_path = os.path.join(model_dir, 'config.json')
    
    if not os.path.exists(args.config_path):
        raise FileNotFoundError(f"配置文件不存在: {args.config_path}")
    
    with open(args.config_path, 'r') as f:
        config = json.load(f)
    
    print(f"\n{'='*80}")
    print(f"评估模型: {args.model_path}")
    print(f"{'='*80}")
    print(f"实验ID: {config['experiment_id']}")
    print(f"模型类型: {config['model_type']}")
    print(f"特征配置: {json.dumps(config['features_config'], indent=2)}")
    print(f"{'='*80}\n")
    
    # 设置环境变量
    os.environ["SINGLE_POINT_FEATURES"] = json.dumps(config['features_config'])
    
    # 加载数据
    print("正在加载数据...")
    data_procurer = single_point_data_procurer()
    data_procurer.load(args.data_file)
    
    all_datasets = data_procurer.process(split=args.train_split)
    
    # 合并数据集
    train_datasets = []
    val_datasets = []
    
    for user_datasets in all_datasets:
        train_dataset, val_dataset = user_datasets
        if len(train_dataset) > 0:
            train_datasets.append(train_dataset)
        if len(val_dataset) > 0:
            val_datasets.append(val_dataset)
    
    # 加载模型
    print("正在加载模型...")
    
    # 获取输入维度
    sample_x, _ = train_datasets[0][0]
    input_dim = sample_x.shape[0]
    
    if config['model_type'] == 'mlp':
        model = SinglePointPredictor.load_from_checkpoint(
            args.model_path,
            input_dim=input_dim,
            hidden_dims=config['model_params']['hidden_dims'],
            dropout=config['model_params']['dropout'],
            activation=config['model_params']['activation']
        )
    else:
        model = SimpleLogisticRegression.load_from_checkpoint(
            args.model_path,
            input_dim=input_dim
        )
    
    print("模型加载完成！")
    
    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = os.path.join(os.path.dirname(args.model_path), f"evaluation_{timestamp}")
    os.makedirs(result_dir, exist_ok=True)
    
    # 评估
    results = {}
    
    if args.eval_split in ['train', 'both']:
        print(f"\n{'='*80}")
        print("评估训练集...")
        print(f"{'='*80}")
        
        train_dataset_combined = ConcatDataset(train_datasets)
        train_loader = DataLoader(
            train_dataset_combined,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )
        
        train_metrics, train_probs, train_targets = evaluate_model(model, train_loader, device)
        results['train'] = train_metrics
        
        print(f"\n训练集结果:")
        print(f"  样本数: {train_metrics['total_samples']}")
        print(f"  正样本: {train_metrics['positive_samples']} ({train_metrics['positive_samples']/train_metrics['total_samples']*100:.2f}%)")
        print(f"  负样本: {train_metrics['negative_samples']} ({train_metrics['negative_samples']/train_metrics['total_samples']*100:.2f}%)")
        print(f"  Accuracy:  {train_metrics['accuracy']:.4f}")
        print(f"  Precision: {train_metrics['precision']:.4f}")
        print(f"  Recall:    {train_metrics['recall']:.4f}")
        print(f"  F1 Score:  {train_metrics['f1_score']:.4f}")
        if train_metrics['auc'] is not None:
            print(f"  AUC:       {train_metrics['auc']:.4f}")
        
        print(f"\n混淆矩阵:")
        print(train_metrics['confusion_matrix'])
        
        print(f"\n分类报告:")
        print(train_metrics['classification_report'])
        
        # 绘图
        if train_metrics['auc'] is not None:
            fpr, tpr, _ = train_metrics['roc_curve']
            plot_roc_curve(fpr, tpr, train_metrics['auc'], 
                          os.path.join(result_dir, 'train_roc_curve.png'))
        
        plot_confusion_matrix(train_metrics['confusion_matrix'],
                            os.path.join(result_dir, 'train_confusion_matrix.png'))
    
    if args.eval_split in ['validation', 'both'] and len(val_datasets) > 0:
        print(f"\n{'='*80}")
        print("评估验证集...")
        print(f"{'='*80}")
        
        val_dataset_combined = ConcatDataset(val_datasets)
        val_loader = DataLoader(
            val_dataset_combined,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )
        
        val_metrics, val_probs, val_targets = evaluate_model(model, val_loader, device)
        results['validation'] = val_metrics
        
        print(f"\n验证集结果:")
        print(f"  样本数: {val_metrics['total_samples']}")
        print(f"  正样本: {val_metrics['positive_samples']} ({val_metrics['positive_samples']/val_metrics['total_samples']*100:.2f}%)")
        print(f"  负样本: {val_metrics['negative_samples']} ({val_metrics['negative_samples']/val_metrics['total_samples']*100:.2f}%)")
        print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
        print(f"  Precision: {val_metrics['precision']:.4f}")
        print(f"  Recall:    {val_metrics['recall']:.4f}")
        print(f"  F1 Score:  {val_metrics['f1_score']:.4f}")
        if val_metrics['auc'] is not None:
            print(f"  AUC:       {val_metrics['auc']:.4f}")
        
        print(f"\n混淆矩阵:")
        print(val_metrics['confusion_matrix'])
        
        print(f"\n分类报告:")
        print(val_metrics['classification_report'])
        
        # 绘图
        if val_metrics['auc'] is not None:
            fpr, tpr, _ = val_metrics['roc_curve']
            plot_roc_curve(fpr, tpr, val_metrics['auc'], 
                          os.path.join(result_dir, 'val_roc_curve.png'))
        
        plot_confusion_matrix(val_metrics['confusion_matrix'],
                            os.path.join(result_dir, 'val_confusion_matrix.png'))
    
    # 保存结果
    results_path = os.path.join(result_dir, 'evaluation_results.json')
    
    # 将numpy数组转换为列表以便JSON序列化
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(convert_to_serializable(item) for item in obj)
        else:
            return obj
    
    results_serializable = convert_to_serializable(results)
    
    # 移除不能序列化的项
    for split in results_serializable:
        if 'roc_curve' in results_serializable[split]:
            del results_serializable[split]['roc_curve']
        if 'classification_report' in results_serializable[split]:
            results_serializable[split]['classification_report_str'] = results_serializable[split]['classification_report']
            del results_serializable[split]['classification_report']
    
    with open(results_path, 'w') as f:
        json.dump({
            'config': config,
            'evaluation_timestamp': timestamp,
            'results': results_serializable
        }, f, indent=2)
    
    print(f"\n{'='*80}")
    print("评估完成！")
    print(f"{'='*80}")
    print(f"结果已保存到: {result_dir}")
    print(f"  - evaluation_results.json")
    if args.eval_split in ['train', 'both']:
        print(f"  - train_roc_curve.png")
        print(f"  - train_confusion_matrix.png")
    if args.eval_split in ['validation', 'both'] and len(val_datasets) > 0:
        print(f"  - val_roc_curve.png")
        print(f"  - val_confusion_matrix.png")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
