"""
实验分析模块：交叉验证、网格搜索（带交叉验证）、模型复杂度分析
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

from models import LogisticRegression, OvRClassifier, OvOClassifier, SoftmaxRegression
from utils import accuracy
from config import RESULT_DIR


def cross_validate(X, y, model_class, n_folds=5, lr=0.1, epochs=100, l2_lambda=0.0):
    """
    使用分层 K 折交叉验证评估模型性能。

    参数:
        X (ndarray): 特征数据
        y (ndarray): 标签
        model_class: 模型类 (OvRClassifier / OvOClassifier / SoftmaxRegression)
        n_folds (int): 折数
        lr, epochs, l2_lambda: 模型超参数

    返回:
        accuracies (list): 每折的准确率列表
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    accuracies = []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # 根据模型类型构建模型
        if model_class == OvRClassifier:
            model = model_class(lambda: LogisticRegression(lr=lr, epochs=epochs, l2_lambda=l2_lambda))
        elif model_class == OvOClassifier:
            model = model_class(lambda: LogisticRegression(lr=lr, epochs=epochs, l2_lambda=l2_lambda))
        elif model_class == SoftmaxRegression:
            model = model_class(lr=lr, epochs=epochs, l2_lambda=l2_lambda)
        else:
            raise ValueError("不支持的模型类型")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        acc = accuracy(y_val, y_pred)
        accuracies.append(acc)

    return accuracies


def grid_search(X_train, y_train, X_test, y_test, n_folds=3, verbose=False):
    """
    带交叉验证的网格搜索：在训练集内部用交叉验证选择最优超参数，
    然后用最佳参数重新训练模型并在测试集上评估。

    参数:
        X_train, y_train: 训练集
        X_test, y_test: 测试集（仅用于最终评估）
        n_folds (int): 交叉验证折数
        verbose (bool): 是否打印每个参数组合的 CV 准确率

    返回:
        results (dict): 各方法的最优参数及对应的 CV 准确率和测试准确率
    """
    lr_list = [0.01, 0.05, 0.1, 0.5]
    epochs_list = [50, 100, 200]
    l2_list = [0.0, 0.01, 0.1, 1.0]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    best_params = {}
    best_cv_acc = {}
    results = {}

    for method_name, ModelClass in [
        ('OvR', OvRClassifier),
        ('OvO', OvOClassifier),
        ('Softmax', SoftmaxRegression)
    ]:
        best_cv_acc[method_name] = 0.0
        best_params[method_name] = (None, None, None)
        print(f"\n--- 网格搜索 (CV): {method_name} ---")

        for lr in lr_list:
            for epochs in epochs_list:
                for l2 in l2_list:
                    cv_accs = []
                    # 在训练集内部做交叉验证
                    for train_idx, val_idx in skf.split(X_train, y_train):
                        X_tr, X_val = X_train[train_idx], X_train[val_idx]
                        y_tr, y_val = y_train[train_idx], y_train[val_idx]

                        if method_name in ['OvR', 'OvO']:
                            model = ModelClass(lambda: LogisticRegression(lr=lr, epochs=epochs, l2_lambda=l2))
                        else:
                            model = ModelClass(lr=lr, epochs=epochs, l2_lambda=l2)

                        model.fit(X_tr, y_tr)
                        cv_accs.append(accuracy(y_val, model.predict(X_val)))

                    mean_cv_acc = np.mean(cv_accs)
                    if verbose:
                        print(f"  lr={lr}, epochs={epochs}, l2={l2} -> CV准确率={mean_cv_acc:.4f}")

                    if mean_cv_acc > best_cv_acc[method_name]:
                        best_cv_acc[method_name] = mean_cv_acc
                        best_params[method_name] = (lr, epochs, l2)

        # 用最佳参数在完整训练集上训练，然后在测试集上评估
        lr, epochs, l2 = best_params[method_name]
        print(f"{method_name} 最佳参数: lr={lr}, epochs={epochs}, l2={l2} | CV准确率={best_cv_acc[method_name]:.4f}")

        if method_name in ['OvR', 'OvO']:
            final_model = ModelClass(lambda: LogisticRegression(lr=lr, epochs=epochs, l2_lambda=l2))
        else:
            final_model = ModelClass(lr=lr, epochs=epochs, l2_lambda=l2)

        final_model.fit(X_train, y_train)
        test_acc = accuracy(y_test, final_model.predict(X_test))
        print(f"  -> 测试集准确率: {test_acc:.4f}")

        results[method_name] = {
            'best_lr': lr,
            'best_epochs': epochs,
            'best_l2': l2,
            'best_cv_acc': best_cv_acc[method_name],
            'test_acc': test_acc
        }

    return results


def analyze_complexity():
    """
    模型复杂度分析：比较不同类别数下 OvR、OvO、Softmax 的参数量和分类器数量。
    生成图表并保存到 result/ 目录。
    """
    print("\n" + "=" * 50)
    print("模型复杂度分析")
    print("=" * 50)

    n_features = 4
    class_counts = [3, 5, 8, 10]

    print("\n参数数量对比 (假设特征数 = 4):")
    print("| 类别数 | OvR 参数量 | OvO 参数量 | Softmax 参数量 |")
    print("|--------|------------|------------|----------------|")
    for K in class_counts:
        ovr_params = K * (n_features + 1)
        ovo_params = (K * (K - 1) // 2) * (n_features + 1)
        softmax_params = K * (n_features + 1)
        print(f"| {K:2d}    | {ovr_params:10d} | {ovo_params:10d} | {softmax_params:14d} |")

    print("\n训练分类器数量对比:")
    print("| 类别数 | OvR 分类器数 | OvO 分类器数 | Softmax 分类器数 |")
    print("|--------|--------------|--------------|------------------|")
    for K in class_counts:
        ovr_count = K
        ovo_count = K * (K - 1) // 2
        softmax_count = 1
        print(f"| {K:2d}    | {ovr_count:12d} | {ovo_count:12d} | {softmax_count:16d} |")

    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    for method, marker in [('OvR', 'o'), ('OvO', 's'), ('Softmax', '^')]:
        params = []
        counts = []
        for K in class_counts:
            if method == 'OvR':
                params.append(K * (n_features + 1))
                counts.append(K)
            elif method == 'OvO':
                params.append((K * (K - 1) // 2) * (n_features + 1))
                counts.append(K * (K - 1) // 2)
            else:
                params.append(K * (n_features + 1))
                counts.append(1)
        ax1.plot(class_counts, params, marker=marker, label=method, linewidth=2)
        ax2.plot(class_counts, counts, marker=marker, label=method, linewidth=2)

    ax1.set_xlabel('类别数')
    ax1.set_ylabel('参数量')
    ax1.set_title('参数量 vs 类别数')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('类别数')
    ax2.set_ylabel('分类器数量')
    ax2.set_title('分类器数量 vs 类别数')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(RESULT_DIR, 'complexity_analysis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n复杂度分析图已保存: {save_path}")
    # 脚本运行默认不弹窗，避免阻塞；调试可自行取消注释
    # plt.show()


def plot_5fold_cv(data, y=None, grid_results=None, save_path=False):
    """
    绘制5折分层交叉验证准确率箱线图，兼容两种调用方式：
    1. 自动计算模式：plot_5fold_cv(X_train, y_train, grid_results, save_path=...)
    2. 预计算结果模式：plot_5fold_cv(cv_results_dict, save_path=...)

    参数:
        data: 训练集特征X（ndarray） 或 预计算的交叉验证结果字典（dict）
        y (ndarray): 训练集标签，自动计算模式下必传
        grid_results (dict): 网格搜索最优参数结果，自动计算模式下必传
        save_path (bool/str): False不保存；True保存到默认路径；传入字符串则保存到指定路径
    """
    # ========== 兼容两种调用方式 ==========
    if isinstance(data, dict):
        # 模式2：直接传入预计算的 cv_results，避免重复训练
        cv_results = data
        all_accs = [cv_results[name]['accs'] for name in cv_results]
        names = list(cv_results.keys())
    else:
        # 模式1：传入 X, y, grid_results，自动计算交叉验证
        X = data
        if y is None or grid_results is None:
            raise ValueError("自动计算模式下必须传入 y 和 grid_results 参数")

        method_configs = [
            ("OvR", OvRClassifier),
            ("OvO", OvOClassifier),
            ("Softmax", SoftmaxRegression)
        ]
        all_accs = []
        names = []

        for name, model_cls in method_configs:
            # 自动读取网格搜索最优超参数
            lr = grid_results[name]['best_lr']
            epochs = grid_results[name]['best_epochs']
            l2 = grid_results[name]['best_l2']
            fold_acc = cross_validate(X, y, model_cls, n_folds=5, lr=lr, epochs=epochs, l2_lambda=l2)
            all_accs.append(fold_acc)
            names.append(name)

    # ========== 绘图 ==========
    fig, ax = plt.subplots(figsize=(8, 5))
    box = ax.boxplot(all_accs, patch_artist=True, showmeans=True)
    ax.set_xticklabels(names)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for patch, c in zip(box['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)

    ax.set_ylabel("单折验证准确率")
    ax.set_title("5折分层交叉验证准确率分布")
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    # ========== 保存逻辑 ==========
    if save_path is True:
        out_path = os.path.join(RESULT_DIR, "five_fold_cv.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"5折交叉验证图已保存: {out_path}")
    elif isinstance(save_path, str):
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"5折交叉验证图已保存: {save_path}")

    # 脚本运行默认不弹窗，避免阻塞；调试可自行取消注释
    # plt.show()
    return all_accs