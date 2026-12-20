# 多分类方法比较实验（公开脱敏版）

手动实现 OvR（One-vs-Rest）、OvO（One-vs-One）、Softmax 三种多分类策略，在相同数据集与模型下系统对比分类精度、训练效率、泛化能力与模型复杂度。

> 本仓库是从本地实验目录导出的**公开脱敏副本**：姓名、学号、邮箱已替换为“已脱敏”。
> 原实验目录不是 git 仓库，因此本导出是全新的单提交仓库，没有未脱敏的历史提交。

## 包含内容

- `pythonProject/src/`：数据生成、模型实现、对照实验、分析与绘图代码。
- `pythonProject/result/`：训练曲线、混淆矩阵、决策边界、交叉验证等实验结果图与汇总表。
- `多分类方法比较实验报告.docx`、`报告_多分类方法比较_脱敏版.pdf`：实验报告（脱敏版，docx 与 PDF 各一份）。

**不包含**：`.venv/`、`__pycache__/`、`.idea/`、编辑临时文件。

## 运行方式

```bash
pip install -r pythonProject/requirements.txt
python pythonProject/src/main.py
```

全局固定随机种子 `random_state=42`，实验可复现。

## 许可

All rights reserved（仅学术使用，引用请注明）（见 `LICENSE`）。
