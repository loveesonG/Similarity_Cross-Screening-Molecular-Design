# postprocess/output.py
# 后处理输出模块：集成 ADMET/PLAPT 后的 analyze_pair_results、
# build_output_paths、build_delivery_wide_table、_annotate_final_status 等。

from pathlib import Path

import pandas as pd

from configs.schema import DELIVERY_WIDE_COLUMNS as _V7_WIDE_COLS
from postprocess.ranking import (
    assign_pareto_fronts,
    cluster_by_butina,
    deduplicate_pair_results,
    pick_cluster_representatives,
    sort_for_pareto_priority,
)
from admet.evaluator import run_admet_filter
from plapt.scorer import run_affinity_scoring

NUMERIC_NA = float("nan")

# 扩展交付宽表列
DELIVERY_WIDE_COLUMNS = [
    "Pair_ID",
    "Target_A",
    "Target_B",
    "Design_SMILES",
    "Method",
    "Filter_Status",
    "Filter_Reason",
    "ADMET_Status",
    "ADMET_Reason",
    "PLAPT_Status",
    "PLAPT_Reason",
    "Score_1",
    "Score_2",
    "Affinity_Balance",
    "Affinity_Diff",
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
]


def build_output_paths(out_file):
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = out_path.suffix if out_path.suffix else ".csv"
    stem = out_path.stem if out_path.suffix else out_path.name
    parent = out_path.parent

    return {
        "handoff": str(out_path if out_path.suffix else parent / f"{stem}.csv"),
        "wide_table": str(parent / f"{stem}.wide{suffix}"),
        "all_candidates": str(parent / f"{stem}.all_candidates{suffix}"),
        "pareto_pool": str(parent / f"{stem}.pareto_clustered{suffix}"),
        "pair_summary": str(parent / f"{stem}.pair_summary{suffix}"),
    }


def build_delivery_wide_table(df):
    """构建精简交付表。"""
    if df.empty:
        return pd.DataFrame(columns=DELIVERY_WIDE_COLUMNS)
    wide = df.copy()
    selected = [col for col in DELIVERY_WIDE_COLUMNS if col in wide.columns]
    return wide[selected].copy()


def _annotate_final_status(df):
    """根据 Filter + ADMET + PLAPT 状态列推导 Final_Status。"""
    if df.empty:
        return df

    out = df.copy()
    final_statuses = []

    for _, row in out.iterrows():
        if row.get("Filter_Status") != "Pass":
            final_statuses.append("Fail_Chemistry")
            continue

        admet = row.get("ADMET_Status", "NotRun_ModelUnavailable")
        plapt = row.get("PLAPT_Status", "NotRun_ModelUnavailable")

        if admet == "Fail":
            final_statuses.append("Fail_ADMET")
        elif plapt in ("NotRun_ModelUnavailable", "NotRun_TargetSequenceMissing", "NotRun_PredictionError"):
            final_statuses.append("NotRun")
        elif admet == "Pass" and plapt == "Pass":
            final_statuses.append("Pass")
        else:
            final_statuses.append("NotRun")

    out["Final_Status"] = final_statuses
    return out


def _sort_all_candidates(df):
    if df.empty:
        return df

    status_rank = {"Pass": 0, "NotRun": 1, "Fail_ADMET": 2, "Fail_Chemistry": 3}
    df = df.copy()
    df["_final_rank"] = (
        df.get("Final_Status", pd.Series(["NotRun"] * len(df)))
        .map(status_rank)
        .fillna(4)
    )
    sort_cols = [
        "Pair_ID", "_final_rank", "Affinity_Balance", "Score_1", "Score_2",
        "HIA", "SA_Score", "QED",
    ]
    available = [c for c in sort_cols if c in df.columns]
    ascending = [True, True, False, False, False, False, True, False][: len(available)]
    df = df.sort_values(by=available, ascending=ascending).drop(columns=["_final_rank"])
    return df


def analyze_pair_results(
    pair_df,
    pareto_top_n,
    cluster_similarity,
    reps_per_cluster,
    handoff_size,
    target_meta_a,
    target_meta_b,
):
    """
    完整后处理流程：
    去重 → ADMET 过滤 → PLAPT 打分 → 4D Pareto → Butina 聚类 → 代表选择。

    返回: (all_with_status_df, clustered_df, handoff_df, summary_dict)
    """
    if pair_df.empty:
        return pair_df, pair_df, pair_df, {
            "Pair_ID": "",
            "Generated_Total": 0,
            "Unique_After_Dedup": 0,
            "HardFilter_Pass": 0,
            "ADMET_Pass": 0,
            "PLAPT_Run": 0,
            "Pareto_Pool_Size": 0,
            "Clusters": 0,
            "Handoff_Selected": 0,
        }

    pair_id = pair_df["Pair_ID"].iloc[0]

    # 去重
    dedup_df = deduplicate_pair_results(pair_df)
    dedup_df["_status_rank"] = dedup_df["Filter_Status"].map({"Pass": 0, "Fail": 1}).fillna(2)
    dedup_df = (
        dedup_df.sort_values(
            by=["_status_rank", "Balance_Similarity", "Mean_Similarity", "SA_Score", "QED"],
            ascending=[True, False, False, True, False],
        )
        .drop(columns=["_status_rank"])
        .reset_index(drop=True)
    )
    print(f"  去重: {len(pair_df)} → {len(dedup_df)} 唯一分子")

    pass_df = dedup_df[dedup_df["Filter_Status"] == "Pass"].copy().reset_index(drop=True)
    if pass_df.empty:
        summary = {
            "Pair_ID": pair_id,
            "Generated_Total": len(pair_df),
            "Unique_After_Dedup": len(dedup_df),
            "HardFilter_Pass": 0,
            "ADMET_Pass": 0,
            "PLAPT_Run": 0,
            "Pareto_Pool_Size": 0,
            "Clusters": 0,
            "Handoff_Selected": 0,
        }
        return dedup_df, pass_df, pass_df, summary

    print(f"  化学过滤通过: {len(pass_df)} 分子")

    # ADMET 评分
    pass_df = run_admet_filter(pass_df)
    admet_pass_count = int((pass_df.get("ADMET_Status", pd.Series()) == "Pass").sum())
    print(f"  ADMET通过: {admet_pass_count}/{len(pass_df)}")

    # PLAPT 亲和力打分
    pass_df = run_affinity_scoring(pass_df, target_meta_a, target_meta_b)
    plapt_run_count = int((pass_df.get("PLAPT_Status", pd.Series()) == "Pass").sum())
    print(f"  PLAPT打分完成: {plapt_run_count}/{len(pass_df)} 成功")

    # 确保 Pareto 所需列存在（PLAPT 未运行时 fallback 到相似度）
    for col in ["Score_1", "Score_2", "HIA"]:
        if col not in pass_df.columns:
            pass_df[col] = NUMERIC_NA

    plapt_missing = pass_df["Score_1"].isna()
    if plapt_missing.any():
        pass_df.loc[plapt_missing, "Score_1"] = pass_df.loc[plapt_missing, "Sim_A"]
        pass_df.loc[plapt_missing, "Score_2"] = pass_df.loc[plapt_missing, "Sim_B"]
        pass_df.loc[plapt_missing, "HIA"] = 0.5

    if "Affinity_Balance" not in pass_df.columns:
        pass_df["Affinity_Balance"] = pass_df[["Score_1", "Score_2"]].min(axis=1)
    if "Affinity_Diff" not in pass_df.columns:
        pass_df["Affinity_Diff"] = (pass_df["Score_1"] - pass_df["Score_2"]).abs()

    # Pareto 分配
    pareto_df = assign_pareto_fronts(pass_df)
    pareto_df = sort_for_pareto_priority(pareto_df)
    pareto_df["Pareto_Rank_Order"] = range(1, len(pareto_df) + 1)
    top_n = min(pareto_top_n, len(pareto_df))
    pareto_pool_df = pareto_df.head(top_n).copy().reset_index(drop=True)
    print(f"  Pareto池: {len(pareto_pool_df)} 分子 (top-{pareto_top_n})")

    # Butina 聚类
    clustered_df = cluster_by_butina(pareto_pool_df, similarity_threshold=cluster_similarity)
    clustered_df["Cluster_Rank_Order"] = clustered_df.groupby("Cluster_ID").cumcount() + 1
    n_clusters = clustered_df["Cluster_ID"].nunique() if not clustered_df.empty else 0
    print(f"  聚类: {n_clusters} 个簇")

    # 代表选择
    handoff_df = pick_cluster_representatives(
        clustered_df,
        reps_per_cluster=reps_per_cluster,
        handoff_size=handoff_size,
    )
    print(f"  交付选择: {len(handoff_df)} 分子")

    # 将 ADMET 和 PLAPT 结果合并回 dedup_df
    # pass_df 包含通过化学过滤的分子的完整评估结果
    # 需要通过 Design_SMILES 作为唯一键将这些列合并回 dedup_df
    merge_cols = ["Design_SMILES", "ADMET_Status", "PLAPT_Status"]
    # 包含 PLAPT 评分相关的列
    for col in ["Score_1", "Score_2", "HIA"]:
        if col in pass_df.columns:
            merge_cols.append(col)

    # 合并时使用 left join 保留 dedup_df 中的所有分子
    dedup_df = dedup_df.merge(
        pass_df[merge_cols],
        on="Design_SMILES",
        how="left",
        suffixes=("", "_new")
    )

    # 处理列名冲突：如果已有这些列，更新为新值
    for col in ["ADMET_Status", "PLAPT_Status", "Score_1", "Score_2", "HIA"]:
        if f"{col}_new" in dedup_df.columns:
            dedup_df[col] = dedup_df[f"{col}_new"].fillna(dedup_df.get(col, pd.Series()))
            dedup_df.drop(columns=[f"{col}_new"], inplace=True)

    all_with_status = _annotate_final_status(dedup_df)

    summary = {
        "Pair_ID": pair_id,
        "Generated_Total": len(pair_df),
        "Unique_After_Dedup": len(dedup_df),
        "HardFilter_Pass": len(pass_df),
        "ADMET_Pass": admet_pass_count,
        "PLAPT_Run": plapt_run_count,
        "Pareto_Pool_Size": len(pareto_pool_df),
        "Clusters": n_clusters,
        "Handoff_Selected": len(handoff_df),
    }
    return all_with_status, clustered_df, handoff_df, summary
