# src/models.py
"""
多分类模型实现
包含：带 L2 正则化的二分类逻辑回归、OvR、OvO、Softmax 多分类器。
"""

import numpy as np


class LogisticRegression:
    """
    二分类逻辑回归模型，支持 L2 正则化（权重衰减）。
    使用梯度下降法训练，记录训练过程中的损失和准确率。
    """

    def __init__(self, lr=0.1, epochs=100, l2_lambda=0.0):
        """
        参数:
            lr (float): 学习率
            epochs (int): 训练轮数
            l2_lambda (float): L2 正则化系数
        """
        self.lr = lr
        self.epochs = epochs
        self.l2_lambda = l2_lambda
        self.w = None          # 权重向量
        self.b = None          # 偏置
        self.loss_history = [] # 每轮训练损失
        self.acc_history = []  # 每轮训练准确率

    def _sigmoid(self, z):
        """Sigmoid 激活函数，防止溢出"""
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        """
        使用梯度下降训练模型。

        参数:
            X (ndarray): 训练数据，形状 (n_samples, n_features)
            y (ndarray): 标签，形状 (n_samples,)，取值 0 或 1
        """
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(self.epochs):
            # 前向传播
            z = X @ self.w + self.b
            y_pred = self._sigmoid(z)

            # 计算损失（交叉熵 + L2 正则化）
            epsilon = 1e-15  # 防止 log(0)
            loss = -np.mean(
                y * np.log(y_pred + epsilon) + (1 - y) * np.log(1 - y_pred + epsilon)
            )
            reg_term = 0.5 * self.l2_lambda * np.sum(self.w ** 2)
            loss += reg_term
            self.loss_history.append(loss)

            # 计算训练准确率
            y_label = (y_pred >= 0.5).astype(int)
            acc = np.mean(y_label == y)
            self.acc_history.append(acc)

            # 梯度计算（含正则化项）
            dw = (1 / n_samples) * X.T @ (y_pred - y) + self.l2_lambda * self.w
            db = (1 / n_samples) * np.sum(y_pred - y)

            # 更新参数
            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict_proba(self, X):
        """返回预测概率 P(y=1|x)"""
        z = X @ self.w + self.b
        return self._sigmoid(z)

    def predict(self, X):
        """返回预测类别（0 或 1）"""
        return (self.predict_proba(X) >= 0.5).astype(int)


class OvRClassifier:
    """
    One-vs-Rest (一对其余) 多分类策略。
    为每个类别训练一个二分类器，预测时选择概率最高的类别。
    """

    def __init__(self, base_estimator):
        """
        参数:
            base_estimator: 二分类器类（需支持 lr, epochs, l2_lambda 参数）
        """
        self.base_estimator = base_estimator
        self.estimators = []   # 每个类别的二分类器
        self.classes = None

    def fit(self, X, y):
        """训练 OvR 模型"""
        self.classes = np.unique(y)
        self.estimators = []
        print(f"OvR: 训练 {len(self.classes)} 个分类器...")
        for c in self.classes:
            y_binary = (y == c).astype(int)
            clf = self.base_estimator()
            clf.fit(X, y_binary)
            self.estimators.append(clf)
            print(f"  分类器 {c} (类别{c} vs 其他) 训练完成，最终acc={clf.acc_history[-1]:.4f}")

    def predict(self, X):
        """
        预测类别：选择概率最大的类别。
        注意：概率值来自每个二分类器的 predict_proba。
        """
        probs = np.array([est.predict_proba(X) for est in self.estimators])
        pred_indices = np.argmax(probs, axis=0)
        return self.classes[pred_indices]


class OvOClassifier:
    """
    One-vs-One (一对一) 多分类策略。
    为每对类别训练一个二分类器，预测时采用投票法。
    """

    def __init__(self, base_estimator):
        self.base_estimator = base_estimator
        self.estimators = []      # 所有二分类器
        self.class_pairs = []     # 对应的类别对
        self.classes = None

    def fit(self, X, y):
        """训练 OvO 模型"""
        self.classes = np.unique(y)
        self.estimators = []
        self.class_pairs = []
        n_classes = len(self.classes)
        n_pairs = n_classes * (n_classes - 1) // 2
        print(f"OvO: 训练 {n_pairs} 个分类器...")
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                c1, c2 = self.classes[i], self.classes[j]
                mask = (y == c1) | (y == c2)
                X_pair = X[mask]
                y_pair = y[mask]
                y_binary = (y_pair == c1).astype(int)  # c1 为正类
                clf = self.base_estimator()
                clf.fit(X_pair, y_binary)
                self.estimators.append(clf)
                self.class_pairs.append((c1, c2))
                print(f"  分类器 {c1} vs {c2} 训练完成")

    def predict(self, X):
        """
        投票预测：每个二分类器投给其预测的类别。
        """
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        votes = np.zeros((n_samples, n_classes))

        # 向量化投票：对每个分类器，预测结果对应其两个类别之一
        for clf, (c1, c2) in zip(self.estimators, self.class_pairs):
            pred = clf.predict(X)  # 1 表示 c1，0 表示 c2
            # 将 c1 和 c2 映射到索引
            idx_c1 = np.where(self.classes == c1)[0][0]
            idx_c2 = np.where(self.classes == c2)[0][0]
            # 对应样本加票
            votes[np.where(pred == 1)[0], idx_c1] += 1
            votes[np.where(pred == 0)[0], idx_c2] += 1

        pred_indices = np.argmax(votes, axis=1)
        return self.classes[pred_indices]


class SoftmaxRegression:
    """
    Softmax 多分类回归，支持 L2 正则化。
    支持在训练时传入验证集，记录验证集损失和准确率。
    """

    def __init__(self, lr=0.1, epochs=100, l2_lambda=0.0):
        self.lr = lr
        self.epochs = epochs
        self.l2_lambda = l2_lambda
        self.W = None          # 权重矩阵 (n_features, n_classes)
        self.b = None          # 偏置 (n_classes,)
        self.classes = None
        self.loss_history = []
        self.acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []

    def _softmax(self, z):
        """Softmax 函数，稳定版本"""
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X, y, X_val=None, y_val=None):
        """
        训练 Softmax 模型。

        参数:
            X (ndarray): 训练数据 (n_samples, n_features)
            y (ndarray): 训练标签 (n_samples,)
            X_val (ndarray, optional): 验证集数据
            y_val (ndarray, optional): 验证集标签
        """
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)

        # 初始化参数
        self.W = np.zeros((n_features, n_classes))
        self.b = np.zeros(n_classes)

        # 将标签转为 one-hot
        y_onehot = np.zeros((n_samples, n_classes))
        for i, c in enumerate(self.classes):
            y_onehot[y == c, i] = 1

        # 处理验证集
        if X_val is not None and y_val is not None:
            n_val = X_val.shape[0]
            y_onehot_val = np.zeros((n_val, n_classes))
            for i, c in enumerate(self.classes):
                y_onehot_val[y_val == c, i] = 1
        else:
            y_onehot_val = None

        print(f"Softmax: 直接训练多分类模型，{n_classes}个类别...")

        for epoch in range(self.epochs):
            # 前向传播
            z = X @ self.W + self.b
            y_pred = self._softmax(z)

            # 损失（交叉熵 + L2 正则化）
            epsilon = 1e-15
            loss = -np.mean(np.sum(y_onehot * np.log(y_pred + epsilon), axis=1))
            reg_term = 0.5 * self.l2_lambda * np.sum(self.W ** 2)
            loss += reg_term
            self.loss_history.append(loss)

            # 训练准确率
            pred_classes = self.classes[np.argmax(y_pred, axis=1)]
            acc = np.mean(pred_classes == y)
            self.acc_history.append(acc)

            # 验证集评估
            if y_onehot_val is not None:
                z_val = X_val @ self.W + self.b
                y_pred_val = self._softmax(z_val)
                loss_val = -np.mean(np.sum(y_onehot_val * np.log(y_pred_val + epsilon), axis=1))
                loss_val += reg_term
                pred_classes_val = self.classes[np.argmax(y_pred_val, axis=1)]
                acc_val = np.mean(pred_classes_val == y_val)
                self.val_loss_history.append(loss_val)
                self.val_acc_history.append(acc_val)

            # 梯度（含正则化）
            dW = (1 / n_samples) * X.T @ (y_pred - y_onehot) + self.l2_lambda * self.W
            db = (1 / n_samples) * np.sum(y_pred - y_onehot, axis=0)

            # 参数更新
            self.W -= self.lr * dW
            self.b -= self.lr * db

        print(f"  训练完成，最终loss={self.loss_history[-1]:.4f}, acc={self.acc_history[-1]:.4f}")

    def predict(self, X):
        """预测类别"""
        z = X @ self.W + self.b
        y_pred = self._softmax(z)
        pred_indices = np.argmax(y_pred, axis=1)
        return self.classes[pred_indices]