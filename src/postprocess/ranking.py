# postprocess/ranking.py
# 去重、4D Pareto 前沿分配、Butina 聚类、代表分子选择。

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.ML.Cluster import Butina

from mol_utils.chem import build_fp


def deduplicate_pair_results(pair_df):
    if pair_df.empty:
        return pair_df

    dedup_rows = []
    for _, group in pair_df.groupby("Design_SMILES", sort=False):
        ranked = group.copy()
        ranked["_pass_rank"] = ranked["Filter_Status"].map({"Pass": 0, "Fail": 1}).fillna(2)
        ranked = ranked.sort_values(
            by=[
                "_pass_rank",
                "Balance_Similarity",
                "Mean_Similarity",
                "SA_Score",
                "QED",
                "Parent_Pair_Similarity",
            ],
            ascending=[True, False, False, True, False, False],
        )
        best = ranked.iloc[0].to_dict()
        best["Duplicate_Count"] = len(group)
        best["Methods_All"] = "|".join(sorted(group["Method"].astype(str).unique()))
        dedup_rows.append(best)

    out = pd.DataFrame(dedup_rows)
    if "_pass_rank" in out.columns:
        out = out.drop(columns=["_pass_rank"])
    return out


def cluster_by_butina(df, similarity_threshold):
    if df.empty:
        return df

    mols = [Chem.MolFromSmiles(smi) for smi in df["Design_SMILES"]]
    fps = [build_fp(mol) for mol in mols]

    dists = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - sim for sim in sims])

    cutoff = 1.0 - similarity_threshold
    clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)

    out = df.copy()
    out["Cluster_ID"] = -1
    out["Cluster_Size"] = 0

    for cluster_id, cluster in enumerate(clusters, start=1):
        cluster_size = len(cluster)
        for idx in cluster:
            out.at[idx, "Cluster_ID"] = cluster_id
            out.at[idx, "Cluster_Size"] = cluster_size

    return out


# ── 4D Pareto 前沿分配（Score_1↑, Score_2↑, HIA↑, SA_Score↓）─────────────────

def dominates(row_i, row_j):
    """4D Pareto dominance: Score_1↑, Score_2↑, HIA↑, SA_Score↓."""
    better_or_equal = (
        row_i["Score_1"] >= row_j["Score_1"]
        and row_i["Score_2"] >= row_j["Score_2"]
        and row_i["HIA"] >= row_j["HIA"]
        and row_i["SA_Score"] <= row_j["SA_Score"]
    )
    strictly_better = (
        row_i["Score_1"] > row_j["Score_1"]
        or row_i["Score_2"] > row_j["Score_2"]
        or row_i["HIA"] > row_j["HIA"]
        or row_i["SA_Score"] < row_j["SA_Score"]
    )
    return better_or_equal and strictly_better


def assign_pareto_fronts(df):
    if df.empty:
        return df

    records = df[["Score_1", "Score_2", "HIA", "SA_Score"]].to_dict("records")
    n = len(records)
    domination_counts = [0] * n
    dominates_list = [[] for _ in range(n)]
    fronts = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if dominates(records[i], records[j]):
                dominates_list[i].append(j)
                domination_counts[j] += 1
            elif dominates(records[j], records[i]):
                dominates_list[j].append(i)
                domination_counts[i] += 1

    for i in range(n):
        if domination_counts[i] == 0:
            fronts[0].append(i)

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


def sort_for_pareto_priority(df):
    if df.empty:
        return df
    return df.sort_values(
        by=["Pareto_Front", "Score_1", "Score_2", "HIA", "SA_Score", "Affinity_Balance", "QED"],
        ascending=[True, False, False, False, True, False, False],
    ).reset_index(drop=True)


def pick_cluster_representatives(df, reps_per_cluster, handoff_size):
    if df.empty:
        return df

    cluster_groups = {}
    cluster_order = []

    for cluster_id, cluster_df in df.groupby("Cluster_ID", sort=False):
        ordered = cluster_df.sort_values(
            by=["Pareto_Front", "Score_1", "Score_2", "HIA", "SA_Score"],
            ascending=[True, False, False, False, True],
        ).reset_index(drop=True)
        cluster_groups[cluster_id] = ordered
        cluster_order.append(
            (
                ordered.iloc[0]["Pareto_Front"],
                -ordered.iloc[0]["Score_1"],
                -ordered.iloc[0]["Score_2"],
                -ordered.iloc[0]["HIA"],
                ordered.iloc[0]["SA_Score"],
                cluster_id,
            )
        )

    cluster_order = [item[-1] for item in sorted(cluster_order)]

    selected_rows = []
    pick_order = 1
    layer = 0
    max_rounds = max(min(reps_per_cluster, len(group)) for group in cluster_groups.values())

    while layer < max_rounds and len(selected_rows) < handoff_size:
        made_progress = False
        for cluster_id in cluster_order:
            cluster_df = cluster_groups[cluster_id]
            if layer >= len(cluster_df) or layer >= reps_per_cluster:
                continue

            row = cluster_df.iloc[layer].to_dict()
            row["Cluster_Representative_Rank"] = layer + 1
            row["Handoff_Pick_Order"] = pick_order
            selected_rows.append(row)
            pick_order += 1
            made_progress = True

            if len(selected_rows) >= handoff_size:
                break

        if not made_progress:
            break
        layer += 1

    return pd.DataFrame(selected_rows)
