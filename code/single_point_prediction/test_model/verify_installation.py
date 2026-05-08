"""
验证单点预测模块安装和配置
"""

import os
import sys
import importlib.util

# 颜色输出
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
RESET = '\033[0m'

def check_mark(passed):
    return f"{GREEN}✓{RESET}" if passed else f"{RED}✗{RESET}"

def print_header(text):
    print(f"\n{'='*80}")
    print(text)
    print('='*80)

def check_file_exists(filepath, description):
    exists = os.path.exists(filepath)
    print(f"{check_mark(exists)} {description}: {filepath}")
    return exists

def check_python_module(module_name):
    try:
        spec = importlib.util.find_spec(module_name)
        exists = spec is not None
        print(f"{check_mark(exists)} Python模块: {module_name}")
        return exists
    except ImportError:
        print(f"{check_mark(False)} Python模块: {module_name}")
        return False

def main():
    print_header("单点预测模块安装验证")
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sp_dir = os.path.join(project_root, "single_point_prediction")
    
    all_passed = True
    
    # 1. 检查目录
    print_header("1. 检查目录结构")
    checks = [
        (sp_dir, "单点预测目录"),
        (os.path.join(sp_dir, "results"), "结果目录"),
    ]
    
    for path, desc in checks:
        if not check_file_exists(path, desc):
            all_passed = False
    
    # 2. 检查核心文件
    print_header("2. 检查核心代码文件")
    core_files = [
        ("single_point_model.py", "模型定义"),
        ("single_point_data_procurer.py", "数据处理器"),
        ("single_point_train.py", "训练脚本"),
        ("single_point_evaluate.py", "评估脚本"),
        ("run_ablation_study.py", "消融实验脚本"),
    ]
    
    for filename, desc in core_files:
        filepath = os.path.join(sp_dir, filename)
        if not check_file_exists(filepath, desc):
            all_passed = False
    
    # 3. 检查文档
    print_header("3. 检查文档文件")
    doc_files = [
        ("README.md", "英文说明文档"),
        ("QUICK_START.md", "快速开始指南"),
        ("使用说明.md", "中文使用说明"),
        ("项目总结.md", "项目总结文档"),
        ("COMPARISON_REPORT.txt", "对比分析报告"),
    ]
    
    for filename, desc in doc_files:
        filepath = os.path.join(sp_dir, filename)
        if not check_file_exists(filepath, desc):
            all_passed = False
    
    # 4. 检查Python依赖
    print_header("4. 检查Python依赖")
    required_modules = [
        "torch",
        "pytorch_lightning",
        "sklearn",
        "numpy",
        "matplotlib",
    ]
    
    for module in required_modules:
        if not check_python_module(module):
            all_passed = False
    
    # 5. 检查数据文件
    print_header("5. 检查数据文件")
    data_file = os.path.join(project_root, "data", "local_data", "storage", "imputed_54users_filtered.json")
    if not check_file_exists(data_file, "训练数据文件"):
        print(f"{YELLOW}⚠{RESET}  数据文件不存在，但不影响代码验证")
    
    # 6. 尝试导入模块
    print_header("6. 尝试导入自定义模块")
    
    sys.path.insert(0, project_root)
    
    try:
        # 尝试导入模型
        from single_point_prediction.single_point_model import SinglePointPredictor, SimpleLogisticRegression
        print(f"{check_mark(True)} 成功导入: SinglePointPredictor")
        print(f"{check_mark(True)} 成功导入: SimpleLogisticRegression")
        
        # 尝试创建一个简单的模型实例
        model = SinglePointPredictor(input_dim=14, hidden_dims=[64, 32])
        print(f"{check_mark(True)} 成功创建模型实例")
        
    except Exception as e:
        print(f"{check_mark(False)} 导入模块失败: {e}")
        all_passed = False
    
    # 7. 检查项目兼容性
    print_header("7. 检查与现有项目的兼容性")
    
    try:
        from data.json_file_procurer import json_file_procurer
        print(f"{check_mark(True)} 可以导入: json_file_procurer")
        
        from data.internal.data_processing import data_processing_util
        print(f"{check_mark(True)} 可以导入: data_processing_util")
        
    except Exception as e:
        print(f"{check_mark(False)} 导入依赖失败: {e}")
        all_passed = False
    
    # 8. 最终结果
    print_header("验证结果")
    
    if all_passed:
        print(f"\n{GREEN}✓ 所有检查通过！{RESET}")
        print(f"\n单点预测模块已正确安装，可以开始使用。")
        print(f"\n快速开始:")
        print(f"  1. 查看使用说明:")
        print(f"     cat {sp_dir}/使用说明.md")
        print(f"\n  2. 训练第一个模型:")
        print(f"     python {sp_dir}/single_point_train.py")
        print(f"\n  3. 运行所有实验:")
        print(f"     python {sp_dir}/run_ablation_study.py")
    else:
        print(f"\n{RED}✗ 部分检查未通过{RESET}")
        print(f"\n请检查上述失败项并解决问题。")
        print(f"\n常见问题:")
        print(f"  - Python依赖缺失: pip install torch pytorch-lightning scikit-learn matplotlib")
        print(f"  - 数据文件缺失: 确保数据文件路径正确")
    
    print()
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
