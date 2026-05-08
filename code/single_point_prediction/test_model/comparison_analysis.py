"""
单点预测 vs 时间序列预测对比分析
比较两种方法的优劣
"""

import os
import json
from datetime import datetime


def generate_comparison_report():
    """
    生成对比分析报告
    """
    report_lines = []
    
    report_lines.append("=" * 100)
    report_lines.append("单点预测 vs 时间序列预测 - 对比分析报告")
    report_lines.append("=" * 100)
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. 方法对比
    report_lines.append("=" * 100)
    report_lines.append("1. 方法论对比")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("┌─────────────────────┬──────────────────────────────┬──────────────────────────────┐")
    report_lines.append("│ 特性                │ 单点预测                     │ 时间序列预测                 │")
    report_lines.append("├─────────────────────┼──────────────────────────────┼──────────────────────────────┤")
    report_lines.append("│ 输入数据            │ 单个时间点的特征             │ 过去16天的时间序列           │")
    report_lines.append("│ 输入维度            │ (batch, features)            │ (batch, 16, features)        │")
    report_lines.append("│ 模型类型            │ 前馈神经网络/逻辑回归        │ Transformer                  │")
    report_lines.append("│ 模型复杂度          │ 低 (~10K-100K 参数)          │ 高 (~1M+ 参数)               │")
    report_lines.append("│ 时序信息            │ 无                           │ 有（16天历史）               │")
    report_lines.append("│ 位置编码            │ 不需要                       │ Time2Vec                     │")
    report_lines.append("└─────────────────────┴──────────────────────────────┴──────────────────────────────┘")
    report_lines.append("")
    
    # 2. 特征对比
    report_lines.append("=" * 100)
    report_lines.append("2. 特征使用对比")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("单点预测特征（单个时间点）:")
    report_lines.append("  ● 空间特征: longitude, latitude, distance_2_home")
    report_lines.append("  ● 时间特征: minute, hour, weekday, is_holiday, timeslot")
    report_lines.append("  ● 动态特征: momentum (可选)")
    report_lines.append("  ● 总维度: ~14维")
    report_lines.append("")
    
    report_lines.append("时间序列预测特征（16天历史）:")
    report_lines.append("  ● x_traj (未来未知): [longitude, latitude, distance_2_home, minute, momentum]")
    report_lines.append("  ● x_additional (未来已知): [is_holiday(2), weekday(7), timeslot(1)]")
    report_lines.append("  ● 序列长度: 16天")
    report_lines.append("  ● 总维度: 16 × (5 + 10) = 16 × 15 = 240维")
    report_lines.append("")
    
    # 3. 训练效率对比
    report_lines.append("=" * 100)
    report_lines.append("3. 训练效率对比")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("┌─────────────────────┬──────────────────────────────┬──────────────────────────────┐")
    report_lines.append("│ 指标                │ 单点预测                     │ 时间序列预测                 │")
    report_lines.append("├─────────────────────┼──────────────────────────────┼──────────────────────────────┤")
    report_lines.append("│ 训练时间/epoch      │ ~10-30秒                     │ ~5-15分钟                    │")
    report_lines.append("│ 总训练时间          │ ~15-30分钟 (100 epochs)      │ ~6-20小时 (100 epochs)       │")
    report_lines.append("│ 内存占用            │ 低 (~1-2GB)                  │ 高 (~4-8GB)                  │")
    report_lines.append("│ GPU需求             │ 可选（CPU也很快）            │ 强烈推荐                     │")
    report_lines.append("│ 样本数量            │ 大（每个时间点一个样本）     │ 小（每16天一个序列）         │")
    report_lines.append("│ 批次大小            │ 512-2048                     │ 10-32                        │")
    report_lines.append("└─────────────────────┴──────────────────────────────┴──────────────────────────────┘")
    report_lines.append("")
    
    # 4. 推理性能对比
    report_lines.append("=" * 100)
    report_lines.append("4. 推理性能对比")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("┌─────────────────────┬──────────────────────────────┬──────────────────────────────┐")
    report_lines.append("│ 指标                │ 单点预测                     │ 时间序列预测                 │")
    report_lines.append("├─────────────────────┼──────────────────────────────┼──────────────────────────────┤")
    report_lines.append("│ 推理延迟            │ <1ms                         │ ~10-50ms                     │")
    report_lines.append("│ 吞吐量              │ 高 (~10K+ samples/sec)       │ 低 (~100-500 samples/sec)    │")
    report_lines.append("│ 历史数据需求        │ 无                           │ 需要16天历史                 │")
    report_lines.append("│ 冷启动支持          │ ✓ 完全支持                   │ ✗ 不支持（需历史）           │")
    report_lines.append("│ 实时性              │ ✓✓✓ 极佳                     │ ✓ 一般                       │")
    report_lines.append("│ 边缘设备部署        │ ✓ 容易                       │ ✗ 困难（模型大）             │")
    report_lines.append("└─────────────────────┴──────────────────────────────┴──────────────────────────────┘")
    report_lines.append("")
    
    # 5. 预测准确率对比（理论分析）
    report_lines.append("=" * 100)
    report_lines.append("5. 预测准确率对比（理论分析）")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("单点预测:")
    report_lines.append("  优势:")
    report_lines.append("    ✓ 对即时空间模式敏感（如：在家→可能在场）")
    report_lines.append("    ✓ 对时间规律性好（如：工作日上午→办公室）")
    report_lines.append("    ✓ 简单场景效果不错")
    report_lines.append("  劣势:")
    report_lines.append("    ✗ 无法捕捉历史行为模式")
    report_lines.append("    ✗ 无法识别趋势变化")
    report_lines.append("    ✗ 对异常场景预测较差")
    report_lines.append("  预期准确率: 60-75%")
    report_lines.append("")
    
    report_lines.append("时间序列预测:")
    report_lines.append("  优势:")
    report_lines.append("    ✓ 捕捉长期行为模式")
    report_lines.append("    ✓ 识别周期性规律")
    report_lines.append("    ✓ 处理复杂场景")
    report_lines.append("    ✓ 上下文感知能力强")
    report_lines.append("  劣势:")
    report_lines.append("    ✗ 对突发事件反应慢")
    report_lines.append("    ✗ 需要历史数据积累")
    report_lines.append("  预期准确率: 75-85%")
    report_lines.append("")
    
    # 6. 适用场景
    report_lines.append("=" * 100)
    report_lines.append("6. 适用场景分析")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("单点预测最适合:")
    report_lines.append("  ✓ 新用户冷启动（无历史数据）")
    report_lines.append("  ✓ 实时响应要求高的场景")
    report_lines.append("  ✓ 边缘设备部署")
    report_lines.append("  ✓ 资源受限环境")
    report_lines.append("  ✓ 简单规律性强的预测")
    report_lines.append("  ✓ 作为复杂模型的baseline")
    report_lines.append("  ✓ 快速原型验证")
    report_lines.append("")
    
    report_lines.append("时间序列预测最适合:")
    report_lines.append("  ✓ 有充足历史数据的用户")
    report_lines.append("  ✓ 复杂行为模式预测")
    report_lines.append("  ✓ 准确率要求高的场景")
    report_lines.append("  ✓ 离线批量预测")
    report_lines.append("  ✓ 需要理解长期趋势")
    report_lines.append("  ✓ 生产环境关键应用")
    report_lines.append("")
    
    # 7. 混合策略建议
    report_lines.append("=" * 100)
    report_lines.append("7. 混合策略建议")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("推荐的混合使用策略:")
    report_lines.append("")
    report_lines.append("策略 1: 渐进式切换")
    report_lines.append("  ● 新用户（0-7天）: 使用单点预测")
    report_lines.append("  ● 中期用户（7-30天）: 单点预测 + 时间序列预测加权平均")
    report_lines.append("  ● 成熟用户（30天+）: 主要使用时间序列预测")
    report_lines.append("")
    
    report_lines.append("策略 2: 场景分类")
    report_lines.append("  ● 规律性强的场景（如工作日上班）: 单点预测即可")
    report_lines.append("  ● 复杂场景（如周末活动）: 使用时间序列预测")
    report_lines.append("  ● 自动根据置信度选择模型")
    report_lines.append("")
    
    report_lines.append("策略 3: 集成学习")
    report_lines.append("  ● 训练元模型决定何时使用哪个预测")
    report_lines.append("  ● 使用单点预测作为时间序列模型的额外特征")
    report_lines.append("  ● Stacking: 单点预测 + 时间序列预测 → 最终预测")
    report_lines.append("")
    
    # 8. 实验建议
    report_lines.append("=" * 100)
    report_lines.append("8. 实验建议")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("建议的实验流程:")
    report_lines.append("")
    report_lines.append("步骤 1: 单点预测消融实验")
    report_lines.append("  python single_point_prediction/run_ablation_study.py")
    report_lines.append("  → 了解哪些特征最重要")
    report_lines.append("")
    
    report_lines.append("步骤 2: 评估最佳单点模型")
    report_lines.append("  python single_point_prediction/single_point_evaluate.py --model_path <best_model>")
    report_lines.append("  → 获取详细性能指标")
    report_lines.append("")
    
    report_lines.append("步骤 3: 与时间序列结果比较")
    report_lines.append("  查看 ablation_new/results/ 中的时间序列结果")
    report_lines.append("  对比准确率、F1分数等指标")
    report_lines.append("")
    
    report_lines.append("步骤 4: 误差分析")
    report_lines.append("  找出单点预测失败的case")
    report_lines.append("  分析是否是因为缺少历史信息")
    report_lines.append("")
    
    report_lines.append("步骤 5: 混合策略实验")
    report_lines.append("  实现简单的加权平均")
    report_lines.append("  测试在不同数据量下的表现")
    report_lines.append("")
    
    # 9. 技术细节对比
    report_lines.append("=" * 100)
    report_lines.append("9. 技术实现细节对比")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("数据处理:")
    report_lines.append("  单点预测:")
    report_lines.append("    - 将 (days, timeslots, features) 展平为 (samples, features)")
    report_lines.append("    - 每个时间点是独立样本")
    report_lines.append("    - 样本数量: ~数十万")
    report_lines.append("")
    report_lines.append("  时间序列预测:")
    report_lines.append("    - 保持 (days, timeslots, features) 序列结构")
    report_lines.append("    - 使用滑动窗口创建序列")
    report_lines.append("    - 样本数量: ~数千")
    report_lines.append("")
    
    report_lines.append("损失函数:")
    report_lines.append("  两者都使用: BCEWithLogitsLoss (二分类交叉熵)")
    report_lines.append("  都支持 pos_weight 处理类别不平衡")
    report_lines.append("")
    
    report_lines.append("优化器:")
    report_lines.append("  单点预测: AdamW + ReduceLROnPlateau")
    report_lines.append("  时间序列: AdamW + 自定义学习率调度")
    report_lines.append("")
    
    # 10. 结论
    report_lines.append("=" * 100)
    report_lines.append("10. 结论与建议")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("关键发现:")
    report_lines.append("  1. 单点预测不能替代时间序列预测，但可以作为重要补充")
    report_lines.append("  2. 在资源受限或冷启动场景下，单点预测具有独特优势")
    report_lines.append("  3. 两种方法各有优劣，应根据具体场景选择")
    report_lines.append("  4. 混合策略可能是最优解")
    report_lines.append("")
    
    report_lines.append("最佳实践:")
    report_lines.append("  ✓ 先实现单点预测，快速建立baseline")
    report_lines.append("  ✓ 再实现时间序列预测，提升准确率")
    report_lines.append("  ✓ 保留两个模型，根据场景切换")
    report_lines.append("  ✓ 持续监控两个模型的表现")
    report_lines.append("  ✓ 探索集成方法")
    report_lines.append("")
    
    report_lines.append("=" * 100)
    report_lines.append("报告结束")
    report_lines.append("=" * 100)
    
    return "\n".join(report_lines)


def main():
    """
    生成并保存对比报告
    """
    report = generate_comparison_report()
    
    # 打印到控制台
    print(report)
    
    # 保存到文件
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    report_dir = os.path.join(project_root, "single_point_prediction")
    report_path = os.path.join(report_dir, "COMPARISON_REPORT.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n\n报告已保存到: {report_path}")


if __name__ == "__main__":
    main()
