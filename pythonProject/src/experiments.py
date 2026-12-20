# src/experiments.py
"""
实验模块：类别数实验、特征维度实验、决策边界可视化、样本量实验
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from models import LogisticRegression, OvRClassifier, OvOClassifier, SoftmaxRegression
from utils import accuracy
from config import RESULT_DIR


# ==================== 类别数实验 ====================
def class_number_experiment():
    """
    类别数实验：固定特征维度为 8，只改变类别数 (3, 5, 8)。
    避免类别数和特征维度同时变化导致的混淆。
    """
    print("\n" + "=" * 50)
    print("类别数实验 (3, 5, 8 类，固定特征维度=8)")
    print("=" * 50)

    class_counts = [3, 5, 8]
    FIXED_FEATURES = 8
    results = {}
    time_results = {}

    for K in class_counts:
        print(f"\n--- 类别数 = {K} ---")
        X, y = make_classification(
            n_samples=600,
            n_features=FIXED_FEATURES,
            n_informative=FIXED_FEATURES,
            n_redundant=0,
            n_classes=K,
            n_clusters_per_class=1,
            random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        LR = 0.1
        EPOCHS = 100
        L2 = 0.0
        acc_dict = {}
        time_dict = {}

        # OvR
        start = time.time()
        ovr = OvRClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
        ovr.fit(X_train, y_train)
        time_dict['OvR'] = time.time() - start
        acc_dict['OvR'] = accuracy(y_test, ovr.predict(X_test))

        # OvO
        start = time.time()
        ovo = OvOClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
        ovo.fit(X_train, y_train)
        time_dict['OvO'] = time.time() - start
        acc_dict['OvO'] = accuracy(y_test, ovo.predict(X_test))

        # Softmax
        start = time.time()
        soft = SoftmaxRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2)
        soft.fit(X_train, y_train)
        time_dict['Softmax'] = time.time() - start
        acc_dict['Softmax'] = accuracy(y_test, soft.predict(X_test))

        results[K] = acc_dict
        time_results[K] = time_dict
        print(f"  准确率: OvR={acc_dict['OvR']:.4f}, OvO={acc_dict['OvO']:.4f}, Softmax={acc_dict['Softmax']:.4f}")
        print(f"  训练时间(秒): OvR={time_dict['OvR']:.3f}, OvO={time_dict['OvO']:.3f}, Softmax={time_dict['Softmax']:.3f}")

    # 准确率 vs 类别数
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    for method in ['OvR', 'OvO', 'Softmax']:
        accs = [results[K][method] for K in class_counts]
        ax1.plot(class_counts, accs, marker='o', label=method, linewidth=2)
    ax1.set_xlabel('类别数')
    ax1.set_ylabel('测试准确率')
    ax1.set_title('类别数对准确率的影响')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    save_path1 = os.path.join(RESULT_DIR, 'class_number_accuracy.png')
    plt.savefig(save_path1, dpi=150, bbox_inches='tight')
    print(f"\n准确率图已保存: {save_path1}")
    plt.show()

    # 时间 vs 类别数
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for method in ['OvR', 'OvO', 'Softmax']:
        times = [time_results[K][method] for K in class_counts]
        ax2.plot(class_counts, times, marker='s', label=method, linewidth=2)
    ax2.set_xlabel('类别数')
    ax2.set_ylabel('训练时间 (秒)')
    ax2.set_title('类别数对训练时间的影响')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    save_path2 = os.path.join(RESULT_DIR, 'class_number_time.png')
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"训练时间图已保存: {save_path2}")
    plt.show()

    return results, time_results


# ==================== 特征维度实验 ====================
def feature_dimension_experiment():
    """特征维度实验 (2, 4, 8, 12, 16 维)"""
    print("\n" + "=" * 50)
    print("特征维度实验 (2, 4, 8, 12, 16 维)")
    print("=" * 50)

    dims = [2, 4, 8, 12, 16]
    results = {}
    for d in dims:
        print(f"\n--- 特征维度 = {d} ---")
        X, y = make_classification(
            n_samples=500,
            n_features=d,
            n_informative=d,
            n_redundant=0,
            n_classes=3,
            n_clusters_per_class=1,
            random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        LR = 0.1
        EPOCHS = 100
        L2 = 0.0
        acc_dict = {}

        ovr = OvRClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
        ovr.fit(X_train, y_train)
        acc_dict['OvR'] = accuracy(y_test, ovr.predict(X_test))

        ovo = OvOClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
        ovo.fit(X_train, y_train)
        acc_dict['OvO'] = accuracy(y_test, ovo.predict(X_test))

        soft = SoftmaxRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2)
        soft.fit(X_train, y_train)
        acc_dict['Softmax'] = accuracy(y_test, soft.predict(X_test))

        results[d] = acc_dict
        print(f"  准确率: OvR={acc_dict['OvR']:.4f}, OvO={acc_dict['OvO']:.4f}, Softmax={acc_dict['Softmax']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ['OvR', 'OvO', 'Softmax']:
        accs = [results[d][method] for d in dims]
        ax.plot(dims, accs, marker='o', label=method, linewidth=2)
    ax.set_xlabel('特征维度')
    ax.set_ylabel('测试准确率')
    ax.set_title('特征维度对准确率的影响')
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_path = os.path.join(RESULT_DIR, 'feature_dimension_accuracy.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n特征维度实验图已保存: {save_path}")
    plt.show()
    return results


# ==================== 决策边界可视化 ====================
def decision_boundary_visualization():
    """决策边界可视化 (2维特征, 3类)"""
    print("\n" + "=" * 50)
    print("决策边界可视化 (2维特征, 3类)")
    print("=" * 50)

    X, y = make_classification(
        n_samples=300,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    LR = 0.1
    EPOCHS = 200
    L2 = 0.0

    ovr = OvRClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
    ovr.fit(X_train, y_train)

    ovo = OvOClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
    ovo.fit(X_train, y_train)

    soft = SoftmaxRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2)
    soft.fit(X_train, y_train)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    models = [ovr, ovo, soft]
    titles = ['OvR 决策边界', 'OvO 决策边界', 'Softmax 决策边界']

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.02),
        np.arange(y_min, y_max, 0.02)
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    for ax, model, title in zip(axes, models, titles):
        Z = model.predict(grid_points)
        Z = Z.reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.Set1)
        ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.Set1)
        ax.set_xlabel('特征1')
        ax.set_ylabel('特征2')
        ax.set_title(title)
        ax.grid(True, alpha=0.2)
        acc = accuracy(y_test, model.predict(X_test))
        ax.text(
            0.05, 0.95, f'测试准确率: {acc:.3f}',
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
        )

    plt.tight_layout()
    save_path = os.path.join(RESULT_DIR, 'decision_boundary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"决策边界图已保存: {save_path}")
    plt.show()


# ==================== 样本量实验 ====================
def sample_size_experiment():
    """
    样本量实验：先生成一份大数据集，固定测试集，
    从训练集中抽样不同大小的子集进行训练，保证数据分布一致。
    """
    print("\n" + "=" * 50)
    print("样本量实验（固定数据分布，抽样训练集）")
    print("=" * 50)

    sample_sizes = [100, 300, 500, 1000, 2000]
    results = {}

    # 生成大数据集（2500条）
    X_full, y_full = make_classification(
        n_samples=2500,
        n_features=4,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42
    )
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
        X_full, y_full, test_size=0.2, random_state=42
    )

    LR = 0.1
    EPOCHS = 100
    L2 = 0.0

    for size in sample_sizes:
        print(f"\n--- 训练样本数 = {size} ---")
        # 从大训练集中随机抽取 size 个样本
        indices = np.random.choice(len(X_train_full), size, replace=False)
        X_train = X_train_full[indices]
        y_train = y_train_full[indices]
        X_test = X_test_full
        y_test = y_test_full

        acc_dict = {}

        ovr = OvRClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
        ovr.fit(X_train, y_train)
        acc_dict['OvR'] = accuracy(y_test, ovr.predict(X_test))

        ovo = OvOClassifier(lambda: LogisticRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2))
        ovo.fit(X_train, y_train)
        acc_dict['OvO'] = accuracy(y_test, ovo.predict(X_test))

        soft = SoftmaxRegression(lr=LR, epochs=EPOCHS, l2_lambda=L2)
        soft.fit(X_train, y_train)
        acc_dict['Softmax'] = accuracy(y_test, soft.predict(X_test))

        results[size] = acc_dict
        print(f"  准确率: OvR={acc_dict['OvR']:.4f}, OvO={acc_dict['OvO']:.4f}, Softmax={acc_dict['Softmax']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ['OvR', 'OvO', 'Softmax']:
        accs = [results[size][method] for size in sample_sizes]
        ax.plot(sample_sizes, accs, marker='o', label=method, linewidth=2)
    ax.set_xlabel('训练样本数')
    ax.set_ylabel('测试准确率')
    ax.set_title('样本量对准确率的影响')
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_path = os.path.join(RESULT_DIR, 'sample_size_accuracy.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n样本量实验图已保存: {save_path}")
    plt.show()

    return results