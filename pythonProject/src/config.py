import os
import matplotlib.pyplot as plt

# ==================== 项目路径配置 ====================
# 动态计算项目根目录与结果输出目录，彻底解决绝对路径硬编码问题
# 适配任意存放目录，跨机器运行无需修改路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # src 目录
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)               # 项目根目录
RESULT_DIR = os.path.join(PROJECT_ROOT, 'result')        # 结果输出目录
os.makedirs(RESULT_DIR, exist_ok=True)                   # 自动创建目录，已存在不报错

# ==================== Matplotlib 全局统一配置 ====================
# 中文兼容：优先匹配系统常见中文字体，最后用无衬线字体兜底，避免乱码报错
plt.rcParams['font.sans-serif'] = [
    'SimHei',          # Windows 黑体
    'Microsoft YaHei', # Windows 微软雅黑
    'Arial Unicode MS',# macOS 中文
    'DejaVu Sans'      # 通用兜底，保证无中文字体时也能正常运行
]
# 解决负号显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

# 全局样式统一，符合学术报告规范
plt.rcParams['font.size'] = 12          # 基础字体大小
plt.rcParams['figure.dpi'] = 150        # 图片分辨率，适配报告插入
plt.rcParams['axes.grid'] = True        # 默认显示网格，提升可读性
plt.rcParams['grid.alpha'] = 0.3        # 网格透明度，不遮挡曲线
plt.rcParams['figure.autolayout'] = True # 自动适配布局，避免标签截断