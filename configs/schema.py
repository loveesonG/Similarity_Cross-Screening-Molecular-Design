# configs/schema.py
# 字符串列表、字典型常量（列名别名、结构警报、输出列定义）。

# ── 结构警报（PAINS catalog 不可用时的备用过滤） ────────────────────────────────
FALLBACK_STRUCTURAL_ALERTS = {
    "PAINS_Quinone":    "[#6](=[#8])[#6][#6](=[#8])",
    "Acyl_halide":      "C(=O)[Cl,Br,I]",
    "Peroxide":         "OO",
    "Isocyanate":       "N=C=O",
    "Nitro_group":      "[N+](=O)[O-]",
    "Michael_Acceptor": "C=CC(=O)[!O;!N]",
    "Aldehyde":         "[CX3H1](=O)[#6]",
}

# ── 输入文件列名别名（按优先级排列） ────────────────────────────────────────────
TARGET_COLUMN_ALIASES = [
    "target_uniprot_id",
    "Query_ID",
    "query_id",
    "uniprot_id",
]

SMILES_COLUMN_ALIASES = [
    "molecular_smiles",
    "Hit_SMILES",
    "hit_smiles",
    "smiles",
]

# ── 交付宽表列定义（下游对接/评分使用） ─────────────────────────────────────────
DELIVERY_WIDE_COLUMNS = [
    "Pair_ID",
    "Target_A",
    "Target_B",
    "Design_SMILES",
    "Method",
    "Filter_Status",
    "Filter_Reason",
    "Sim_A",
    "Sim_B",
    "Parent_Pair_Similarity",
    "SA_Score",
    "QED",
    "MW",
    "LogP",
    "RotBonds",
    "HeavyAtoms",
    "Pareto_Front",
    "Cluster_ID",
    "Cluster_Size",
    "Cluster_Representative_Rank",
    "Handoff_Pick_Order",
]
