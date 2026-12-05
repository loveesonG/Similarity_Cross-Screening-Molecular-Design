# configs/params.py
# 所有数值型常量（阈值、超参数）。修改这里即可调整 pipeline 行为，无需改动业务代码。

# ── 输入分子预过滤 ─────────────────────────────────────────────────────────────
MAX_INPUT_MOL_WEIGHT = 850    # 输入分子最大分子量（Da）
MAX_INPUT_ATOMS = 60          # 输入分子最大重原子数
MCS_TIMEOUT = 1               # MCS 计算超时（秒）
MIN_MCS_ATOMS = 6             # MCS 最小匹配原子数，低于此值视为无意义骨架

# ── 硬过滤（对接友好 + 成药性 + 可合成性） ─────────────────────────────────────
MIN_MOL_WEIGHT = 250          # 设计分子最小分子量（Da）
MAX_MOL_WEIGHT = 800          # 设计分子最大分子量（Da）
MIN_HEAVY_ATOMS = 15          # 最小重原子数
MIN_ROTATABLE_BONDS = 2       # 最小可旋转键数（过低 → 太刚性）
MAX_ROTATABLE_BONDS = 10      # 最大可旋转键数（过高 → 柔性熵惩罚）
SA_SCORE_CUTOFF = 7.5         # SA Score 上限（1=易合成，10=难合成）
QED_CUTOFF = 0.35             # QED 下限（Quantitative Estimate of Drug-likeness）

# ── 后处理：Pareto + Butina 聚类 + 交付 ────────────────────────────────────────
PARETO_TOP_N = 500                  # Pareto 排序后保留的分子池大小
# Butina 算法使用距离阈值 = 1 - similarity_threshold
CLUSTER_SIMILARITY_THRESHOLD = 0.35  # 聚类相似度阈值（推荐 0.3~0.4）
REPRESENTATIVES_PER_CLUSTER = 2      # 每个聚类最多取几个代表分子
HANDOFF_SIZE = 100                   # 最终交付分子数上限

# ── 分子指纹 ──────────────────────────────────────────────────────────────────
FP_RADIUS = 2     # Morgan 指纹半径
FP_NBITS = 1024   # Morgan 指纹位数
