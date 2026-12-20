"""
多分类方法比较实验主程序
包含：数据集生成、三类多分类方法（OvR, OvO, Softmax）、
类别数实验、特征维度实验、样本量实验、决策边界可视化、
网格搜索、交叉验证、模型复杂度分析及结果导出。
"""

import numpy as np
import os
import matplotlib.pyplot as plt

# ===================== 核心兼容性修改（必改项） =====================
# 1. 全局固定随机种子，保证不同机器、不同环境运行结果完全一致
np.random.seed(42)

# 2. 动态计算项目路径，彻底解决绝对路径硬编码报错问题
#    自动适配任意存放目录，无需手动修改路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # src目录
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)               # 项目根目录
RESULT_DIR = os.path.join(PROJECT_ROOT, "result")        # 结果输出目录
os.makedirs(RESULT_DIR, exist_ok=True)                   # 自动创建目录，已存在不报错

# 3. Matplotlib 全局中文兼容，避免中文标题/坐标轴显示为方块
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题
# ===================================================================

from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

# 本地模块
from models import LogisticRegression, OvRClassifier, OvOClassifier, SoftmaxRegression
from utils import (
    generate_data,
    accuracy,
    plot_training_curves,
    print_results,
    classification_report_manual,
    plot_confusion_matrix
)
# 注：已在上方动态定义 RESULT_DIR，若原config.py为绝对路径，以上方定义为准
# from config import RESULT_DIR
from experiments import (
    class_number_experiment,
    feature_dimension_experiment,
    decision_boundary_visualization,
    sample_size_experiment
)
from analysis import (
    cross_validate,
    grid_search,
    analyze_complexity,
    plot_5fold_cv
)


def export_results_to_markdown(
        class_results, time_results,
        feature_results, sample_results,
        grid_results, cv_results,
        save_path
):
    """将实验结果汇总为 Markdown 表格，便于直接插入报告。"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("# 多分类实验汇总\n\n")

        # 1. 类别数实验 - 准确率
        f.write("## 1. 类别数实验\n\n")
        f.write("| 类别数 | OvR 准确率 | OvO 准确率 | Softmax 准确率 |\n")
        f.write("|--------|------------|------------|----------------|\n")
        for K in [3, 5, 8]:
            if K in class_results:
                f.write(
                    f"| {K}      | {class_results[K]['OvR']:.4f}    | "
                    f"{class_results[K]['OvO']:.4f}    | "
                    f"{class_results[K]['Softmax']:.4f}      |\n"
                )
        f.write("\n")

        # 2. 类别数实验 - 训练时间
        f.write("## 2. 类别数实验 - 训练时间\n\n")
        f.write("| 类别数 | OvR 时间(s) | OvO 时间(s) | Softmax 时间(s) |\n")
        f.write("|--------|-------------|-------------|-----------------|\n")
        for K in [3, 5, 8]:
            if K in time_results:
                f.write(
                    f"| {K}      | {time_results[K]['OvR']:.3f}      | "
                    f"{time_results[K]['OvO']:.3f}      | "
                    f"{time_results[K]['Softmax']:.3f}       |\n"
                )
        f.write("\n")

        # 3. 特征维度实验
        f.write("## 3. 特征维度实验\n\n")
        f.write("| 特征维度 | OvR 准确率 | OvO 准确率 | Softmax 准确率 |\n")
        f.write("|----------|------------|------------|----------------|\n")
        for d in [2, 4, 8, 12, 16]:
            if d in feature_results:
                f.write(
                    f"| {d}        | {feature_results[d]['OvR']:.4f}    | "
                    f"{feature_results[d]['OvO']:.4f}    | "
                    f"{feature_results[d]['Softmax']:.4f}      |\n"
                )
        f.write("\n")

        # 4. 样本量实验
        f.write("## 4. 样本量实验\n\n")
        f.write("| 训练样本数 | OvR 准确率 | OvO 准确率 | Softmax 准确率 |\n")
        f.write("|------------|------------|------------|----------------|\n")
        for size in [100, 300, 500, 1000, 2000]:
            if size in sample_results:
                f.write(
                    f"| {size}        | {sample_results[size]['OvR']:.4f}    | "
                    f"{sample_results[size]['OvO']:.4f}    | "
                    f"{sample_results[size]['Softmax']:.4f}      |\n"
                )
        f.write("\n")

        # 5. 网格搜索最佳参数
        f.write("## 5. 网格搜索最佳参数\n\n")
        f.write("| 方法 | 学习率 | 轮数 | L2 | 交叉验证准确率 | 测试准确率 |\n")
        f.write("|------|--------|------|-----|----------------|------------|\n")
        for method, info in grid_results.items():
            f.write(
                f"| {method} | {info['best_lr']} | {info['best_epochs']} | "
                f"{info['best_l2']} | {info['best_cv_acc']:.4f} | {info['test_acc']:.4f} |\n"
            )
        f.write("\n")

        # 6. 交叉验证结果
        f.write("## 6. 交叉验证结果\n\n")
        f.write("| 方法 | 5折准确率 (均值 ± 标准差) |\n")
        f.write("|------|---------------------------|\n")
        for method, info in cv_results.items():
            f.write(f"| {method} | {info['mean']:.4f} ± {info['std']:.4f} |\n")
        f.write("\n")


def main():
    """执行所有实验并生成结果图表与汇总表格。"""
    print("=" * 60)
    print("多分类方法比较实验")
    print("=" * 60)

    # ---------- 1. 基准数据集训练演示（包含作业要求的训练曲线） ----------
    print("\n【1】基准数据集训练演示")
    X_train, X_test, y_train, y_test = generate_data(
        n_samples=500,
        n_features=4,
        n_classes=3,
        random_state=42
    )

    # 超参数
    LR = 0.1
    EPOCHS = 100
    L2 = 0.01

    # 训练三种方法并记录历史
    print("训练 OvR...")
    ovr_model = OvRClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
    ovr_model.fit(X_train, y_train)
    # 收集 OvR 的历史（取所有分类器历史平均值）
    ovr_loss = np.mean([est.loss_history for est in ovr_model.estimators], axis=0)
    ovr_acc = np.mean([est.acc_history for est in ovr_model.estimators], axis=0)
    y_pred_ovr = ovr_model.predict(X_test)
    acc_ovr = accuracy(y_test, y_pred_ovr)

    print("训练 OvO...")
    ovo_model = OvOClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
    ovo_model.fit(X_train, y_train)
    ovo_loss = np.mean([est.loss_history for est in ovo_model.estimators], axis=0)
    ovo_acc = np.mean([est.acc_history for est in ovo_model.estimators], axis=0)
    y_pred_ovo = ovo_model.predict(X_test)
    acc_ovo = accuracy(y_test, y_pred_ovo)

    print("训练 Softmax...")
    softmax_model = SoftmaxRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2)
    softmax_model.fit(X_train, y_train)
    soft_loss = softmax_model.loss_history
    soft_acc = softmax_model.acc_history
    y_pred_soft = softmax_model.predict(X_test)
    acc_soft = accuracy(y_test, y_pred_soft)

    # 汇总结果用于绘制训练曲线
    results = {
        'OvR': {'loss': ovr_loss.tolist(), 'acc': ovr_acc.tolist(), 'test_acc': acc_ovr},
        'OvO': {'loss': ovo_loss.tolist(), 'acc': ovo_acc.tolist(), 'test_acc': acc_ovo},
        'Softmax': {'loss': soft_loss, 'acc': soft_acc, 'test_acc': acc_soft}
    }
    print_results(results)  # 打印性能对比

    # 绘制训练损失和准确率曲线（作业要求）
    plot_training_curves(results, save_path=os.path.join(RESULT_DIR, 'training_curves.png'))

    # 生成混淆矩阵和分类报告（作业拓展）
    classes = np.unique(y_test)
    print("\n【OvR 分类报告】")
    report_ovr, cm_ovr = classification_report_manual(y_test, y_pred_ovr, classes)
    print(f"混淆矩阵:\n{cm_ovr}")
    for c in classes:
        r = report_ovr[c]
        print(
            f"  类别 {c}: Prec={r['precision']:.4f}, Recall={r['recall']:.4f}, F1={r['f1']:.4f}, Support={r['support']}")
    print(
        f"宏平均: Prec={report_ovr['macro_avg']['precision']:.4f}, Recall={report_ovr['macro_avg']['recall']:.4f}, F1={report_ovr['macro_avg']['f1']:.4f}")
    plot_confusion_matrix(cm_ovr, classes, title='OvR Confusion Matrix',
                          save_path=os.path.join(RESULT_DIR, 'cm_ovr.png'))

    print("\n【OvO 分类报告】")
    report_ovo, cm_ovo = classification_report_manual(y_test, y_pred_ovo, classes)
    print(f"混淆矩阵:\n{cm_ovo}")
    for c in classes:
        r = report_ovo[c]
        print(
            f"  类别 {c}: Prec={r['precision']:.4f}, Recall={r['recall']:.4f}, F1={r['f1']:.4f}, Support={r['support']}")
    print(
        f"宏平均: Prec={report_ovo['macro_avg']['precision']:.4f}, Recall={report_ovo['macro_avg']['recall']:.4f}, F1={report_ovo['macro_avg']['f1']:.4f}")
    plot_confusion_matrix(cm_ovo, classes, title='OvO Confusion Matrix',
                          save_path=os.path.join(RESULT_DIR, 'cm_ovo.png'))

    print("\n【Softmax 分类报告】")
    report_soft, cm_soft = classification_report_manual(y_test, y_pred_soft, classes)
    print(f"混淆矩阵:\n{cm_soft}")
    for c in classes:
        r = report_soft[c]
        print(
            f"  类别 {c}: Prec={r['precision']:.4f}, Recall={r['recall']:.4f}, F1={r['f1']:.4f}, Support={r['support']}")
    print(
        f"宏平均: Prec={report_soft['macro_avg']['precision']:.4f}, Recall={report_soft['macro_avg']['recall']:.4f}, F1={report_soft['macro_avg']['f1']:.4f}")
    plot_confusion_matrix(cm_soft, classes, title='Softmax Confusion Matrix',
                          save_path=os.path.join(RESULT_DIR, 'cm_soft.png'))

    # ---------- 2. 类别数实验 ----------
    print("\n【2】类别数实验")
    class_results, time_results = class_number_experiment()

    # ---------- 3. 特征维度实验 ----------
    print("\n【3】特征维度实验")
    feature_results = feature_dimension_experiment()

    # ---------- 4. 决策边界可视化 ----------
    print("\n【4】决策边界可视化")
    decision_boundary_visualization()

    # ---------- 5. 样本量实验 ----------
    print("\n【5】样本量实验")
    sample_results = sample_size_experiment()

    # ---------- 6. 超参数网格搜索 ----------
    print("\n【6】超参数网格搜索")
    # 重新生成数据集用于网格搜索（避免与前面实验耦合）
    X_train_gs, X_test_gs, y_train_gs, y_test_gs = generate_data(
        n_samples=500,
        n_features=4,
        n_classes=3,
        random_state=42
    )
    grid_results = grid_search(
        X_train_gs, y_train_gs,
        X_test_gs, y_test_gs,
        verbose=False  # 设为 True 可显示每个参数组合结果
    )
    print("\n网格搜索最佳参数汇总：")
    for method, info in grid_results.items():
        print(
            f"  {method:10s} | lr={info['best_lr']} | epochs={info['best_epochs']} | "
            f"L2={info['best_l2']} | CV_acc={info['best_cv_acc']:.4f} | test_acc={info['test_acc']:.4f}"
        )

    # ---------- 7. 5折分层交叉验证（修正版：仅训练集 + 最优超参） ----------
    print("\n【7】5 折交叉验证")
    cv_results = {}
    for method_name, ModelClass in [
        ('OvR', OvRClassifier),
        ('OvO', OvOClassifier),
        ('Softmax', SoftmaxRegression)
    ]:
        # 自动取用网格搜索得到的各模型最优超参数
        best_lr = grid_results[method_name]['best_lr']
        best_epochs = grid_results[method_name]['best_epochs']
        best_l2 = grid_results[method_name]['best_l2']

        accs = cross_validate(
            X_train_gs, y_train_gs, ModelClass,
            n_folds=5, lr=best_lr, epochs=best_epochs, l2_lambda=best_l2
        )
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        cv_results[method_name] = {'accs': accs, 'mean': mean_acc, 'std': std_acc}
        print(f"{method_name}: 5折准确率 = {[round(a, 4) for a in accs]}")
        print(f"  -> 均值: {mean_acc:.4f} ± {std_acc:.4f}")

    # 生成5折交叉验证箱线图（对应4.6节配图）
    plot_5fold_cv(
        X_train_gs, y_train_gs, grid_results,
        save_path=os.path.join(RESULT_DIR, 'five_fold_cv.png')
    )

    # ---------- 8. 模型复杂度分析 ----------
    print("\n【8】模型复杂度分析")
    analyze_complexity()

    # ---------- 9. 导出实验结果表格 ----------
    print("\n【9】导出实验结果表格")
    md_path = os.path.join(RESULT_DIR, 'experiment_results.md')
    export_results_to_markdown(
        class_results, time_results,
        feature_results, sample_results,
        grid_results, cv_results,
        md_path
    )
    print(f"实验表格已保存至: {md_path}")

    print("\n" + "=" * 60)
    print("全部完成！结果已保存至:", RESULT_DIR)
    print("=" * 60)


if __name__ == '__main__':
    main()