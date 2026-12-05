# postprocess/evaluator.py
# 综合评价模块：支持 single（单靶）和 double（双靶）两种模式。
# 可独立调用，不依赖 pipeline 生成结果；复用 admet/plapt/ranking 各原子级函数。
# 对外暴露 evaluate_molecules() 和 DELIVERY_WIDE_COLUMNS_SINGLE。

import math

import pandas as pd
from rdkit import Chem

from admet.evaluator import run_admet_filter
from configs.params import (
    CLUSTER_SIMILARITY_THRESHOLD,
    HANDOFF_SIZE,
    PARETO_TOP_N,
    REPRESENTATIVES_PER_CLUSTER,
)
from mol_utils.chem import calculate_props
from plapt.scorer import predict_affinity_batch, run_affinity_scoring
from postprocess.ranking import (
    assign_pareto_fronts,
    cluster_by_butina,
    pick_cluster_representatives,
    sort_for_pareto_priority,
)

NUMERIC_NA = float("nan")

# single 模式交付宽表列（去掉双靶无意义列）
DELIVERY_WIDE_COLUMNS_SINGLE = [
    "Molecule_ID",
    "Target_A",
    "Design_SMILES",
    "Method",
    "ADMET_Status",
    "ADMET_Reason",
    "PLAPT_Status",
    "PLAPT_Reason",
    "Score_1",
    "Affinity_Balance",
    "HIA",
    "QED",
    "hERG_prob",
    "AMES_prob",
    "DILI_prob",
    "BBB_prob",
    "Fsp3",
    "SA_Score",
    "MW",
    "LogP",
    "RotBonds",
    "HeavyAtoms",
    "Pareto_Front",
    "Cluster_ID",
    "Cluster_Size",
    "Cluster_Representative_Rank",
    "Handoff_Pick_Order",
    "Final_Status",
]


# ── 内部辅助：属性补全 ─────────────────────────────────────────────────────────

def _fill_missing_props(df):
    """对 SA_Score/QED/MW/LogP/RotBonds/HeavyAtoms 缺失列用 calculate_props 补全。"""
    prop_cols = ["SA_Score", "QED", "MW", "LogP", "RotBonds", "HeavyAtoms"]
    missing = [c for c in prop_cols if c not in df.columns]
    if not missing:
        return df

    out = df.copy()
    for col in missing:
        out[col] = NUMERIC_NA

    for idx, row in out.iterrows():
        smi = row.get("Design_SMILES", "")
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        props = calculate_props(mol)
        for col in missing:
            if col in props:
                out.at[idx, col] = props[col]

    return out


# ── 内部辅助：single 模式 PLAPT ───────────────────────────────────────────────

def _run_affinity_scoring_single(df, target_meta_a):
    """
    单靶 PLAPT 打分：只预测 Score_1；Score_2 设为 NaN；Affinity_Balance = Score_1。
    """
    if df.empty:
        return df

    smiles_list = df["Design_SMILES"].tolist()
    status_a, reason_a, score_1 = predict_affinity_batch(
        smiles_list,
        target_meta_a["sequence"],
        target_meta_a["id"],
    )

    out = df.copy()
    out["PLAPT_Status"] = status_a
    out["PLAPT_Reason"] = reason_a
    out["Score_1"] = score_1
    out["Score_2"] = NUMERIC_NA
    out["Affinity_Balance"] = [
        round(float(v), 4) if not (isinstance(v, float) and math.isnan(v)) else NUMERIC_NA
        for v in score_1
    ]
    out["Affinity_Diff"] = NUMERIC_NA
    return out


# ── 内部辅助：single 模式 3D Pareto ──────────────────────────────────────────

def _dominates_single(row_i, row_j):
    """3D Pareto dominance: Score_1↑, HIA↑, SA_Score↓。"""
    better_or_equal = (
        row_i["Score_1"] >= row_j["Score_1"]
        and row_i["HIA"] >= row_j["HIA"]
        and row_i["SA_Score"] <= row_j["SA_Score"]
    )
    strictly_better = (
        row_i["Score_1"] > row_j["Score_1"]
        or row_i["HIA"] > row_j["HIA"]
        or row_i["SA_Score"] < row_j["SA_Score"]
    )
    return better_or_equal and strictly_better


def _assign_pareto_fronts_single(df):
    """3D Pareto 分配（Score_1 / HIA / SA_Score）。"""
    if df.empty:
        return df

    records = df[["Score_1", "HIA", "SA_Score"]].to_dict("records")
    n = len(records)
    domination_counts = [0] * n
    dominates_list = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            if _dominates_single(records[i], records[j]):
                dominates_list[i].append(j)
                domination_counts[j] += 1
            elif _dominates_single(records[j], records[i]):
                dominates_list[j].append(i)
                domination_counts[i] += 1

    fronts = [[i for i in range(n) if domination_counts[i] == 0]]
    pareto_front = [None] * n
    current_front = 0

    while current_front < len(fronts) and fronts[current_front]:
        next_front = []
        for idx in fronts[current_front]:
            pareto_front[idx] = current_front + 1
            for dominated_idx in dominates_list[idx]:
                domination_counts[dominated_idx] -= 1
                if domination_counts[dominated_idx] == 0:
                    next_front.append(dominated_idx)
        current_front += 1
        if next_front:
            fronts.append(next_front)

    out = df.copy()
    out["Pareto_Front"] = pareto_front
    return out


def _sort_for_pareto_single(df):
    """single 模式排序：Pareto_Front↑ Score_1↓ HIA↓ SA_Score↑ QED↓。"""
    if df.empty:
        return df
    cols = ["Pareto_Front", "Score_1", "HIA", "SA_Score", "QED"]
    asc = [True, False, False, True, False]
    available = [(c, a) for c, a in zip(cols, asc) if c in df.columns]
    if not available:
        return df
    sort_cols, sort_asc = zip(*available)
    return df.sort_values(by=list(sort_cols), ascending=list(sort_asc)).reset_index(drop=True)


# ── 内部辅助：Final_Status 标注 ───────────────────────────────────────────────

def _annotate_final_status_generic(df, mode):
    """
    通用 Final_Status 标注。
    double: 复用 output 模块逻辑（Filter + ADMET + PLAPT 三重门）。
    single: Filter + ADMET + Score_1 是否有效。
    """
    if df.empty:
        return df

    out = df.copy()
    statuses = []

    for _, row in out.iterrows():
        # 化学过滤（若原始数据无此列则视为 Pass）
        filter_status = row.get("Filter_Status", "Pass")
        if filter_status != "Pass":
            statuses.append("Fail_Chemistry")
            continue

        admet = row.get("ADMET_Status", "NotRun_ModelUnavailable")
        if admet == "Fail":
            statuses.append("Fail_ADMET")
            continue

        if mode == "single":
            score_1 = row.get("Score_1", NUMERIC_NA)
            if isinstance(score_1, float) and math.isnan(score_1):
                statuses.append("NotRun")
            elif admet == "Pass":
                statuses.append("Pass")
            else:
                statuses.append("NotRun")
        else:
            plapt = row.get("PLAPT_Status", "NotRun_ModelUnavailable")
            if plapt in ("NotRun_ModelUnavailable", "NotRun_TargetSequenceMissing", "NotRun_PredictionError"):
                statuses.append("NotRun")
            elif admet == "Pass" and plapt == "Pass":
                statuses.append("Pass")
            else:
                statuses.append("NotRun")

    out["Final_Status"] = statuses
    return out


# ── 公开入口 ──────────────────────────────────────────────────────────────────

def evaluate_molecules(
    df,
    mode,
    target_meta_a,
    target_meta_b=None,
    pareto_top_n=PARETO_TOP_N,
    cluster_similarity=CLUSTER_SIMILARITY_THRESHOLD,
    reps_per_cluster=REPRESENTATIVES_PER_CLUSTER,
    handoff_size=HANDOFF_SIZE,
):
    """
    对外部输入的候选分子 DataFrame 执行综合评价流程。

    参数
    ----
    df             : 输入 DataFrame，必须含 "Design_SMILES" 列
    mode           : "single"（单靶）或 "double"（双靶）
    target_meta_a  : {"id": str, "sequence": str}
    target_meta_b  : double 模式必填；single 模式传 None
    pareto_top_n   : Pareto 池截取前 N 名
    cluster_similarity : Butina 聚类相似度阈值
    reps_per_cluster   : 每簇最多代表数
    handoff_size       : 最终交付分子数上限

    返回
    ----
    (all_with_status_df, clustered_df, handoff_df, summary_dict)
    格式与 analyze_pair_results 一致，可直接接入 build_output_paths / build_delivery_wide_table。
    """
    if mode not in ("single", "double"):
        raise ValueError(f"mode must be 'single' or 'double', got {mode!r}")
    if mode == "double" and target_meta_b is None:
        raise ValueError("target_meta_b is required for double mode")

    empty_summary = {
        "Mode": mode,
        "Input_Total": 0,
        "ADMET_Pass": 0,
        "PLAPT_Run": 0,
        "Pareto_Pool_Size": 0,
        "Clusters": 0,
        "Handoff_Selected": 0,
    }

    if df.empty:
        return df, df, df, empty_summary

    # [1] 补全属性列
    df = _fill_missing_props(df)

    # [2] ADMET 过滤
    df = run_admet_filter(df)
    admet_pass_count = int((df.get("ADMET_Status", pd.Series()) == "Pass").sum())

    # [3] PLAPT 亲和力打分
    if mode == "double":
        df = run_affinity_scoring(df, target_meta_a, target_meta_b)
    else:
        df = _run_affinity_scoring_single(df, target_meta_a)

    plapt_run_count = int((df.get("PLAPT_Status", pd.Series()) == "Pass").sum())

    # [4] Score 缺失 fallback（兼容 pipeline 输出中有 Sim_A/Sim_B 的情况）
    for col in ["Score_1", "Score_2", "HIA"]:
        if col not in df.columns:
            df[col] = NUMERIC_NA

    if mode == "double":
        plapt_missing = df["Score_1"].isna()
        if plapt_missing.any():
            if "Sim_A" in df.columns:
                df.loc[plapt_missing, "Score_1"] = df.loc[plapt_missing, "Sim_A"]
            if "Sim_B" in df.columns:
                df.loc[plapt_missing, "Score_2"] = df.loc[plapt_missing, "Sim_B"]
            df.loc[plapt_missing, "HIA"] = 0.5

    # [5] Pareto 分配
    if mode == "double":
        pareto_df = assign_pareto_fronts(df)
        pareto_df = sort_for_pareto_priority(pareto_df)
    else:
        pareto_df = _assign_pareto_fronts_single(df)
        pareto_df = _sort_for_pareto_single(pareto_df)

    pareto_df["Pareto_Rank_Order"] = range(1, len(pareto_df) + 1)

    # [6] top-N 截取
    top_n = min(pareto_top_n, len(pareto_df))
    pareto_pool_df = pareto_df.head(top_n).copy().reset_index(drop=True)

    # [7] Butina 聚类
    clustered_df = cluster_by_butina(pareto_pool_df, similarity_threshold=cluster_similarity)
    if not clustered_df.empty:
        clustered_df["Cluster_Rank_Order"] = (
            clustered_df.groupby("Cluster_ID").cumcount() + 1
        )

    # [8] 代表选择
    handoff_df = pick_cluster_representatives(
        clustered_df,
        reps_per_cluster=reps_per_cluster,
        handoff_size=handoff_size,
    )

    # [9] Final_Status 标注（作用于全量 df，不只是 pareto pool）
    all_with_status = _annotate_final_status_generic(df, mode)

    summary = {
        "Mode": mode,
        "Input_Total": len(df),
        "ADMET_Pass": admet_pass_count,
        "PLAPT_Run": plapt_run_count,
        "Pareto_Pool_Size": len(pareto_pool_df),
        "Clusters": clustered_df["Cluster_ID"].nunique() if not clustered_df.empty else 0,
        "Handoff_Selected": len(handoff_df),
    }

    return all_with_status, clustered_df, handoff_df, summary


def build_delivery_wide_table_single(df):
    """为 single 模式构建精简交付表。"""
    if df.empty:
        return pd.DataFrame(columns=DELIVERY_WIDE_COLUMNS_SINGLE)
    selected = [col for col in DELIVERY_WIDE_COLUMNS_SINGLE if col in df.columns]
    return df[selected].copy()
