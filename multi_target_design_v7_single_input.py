# -*- coding: utf-8 -*-
"""
v7 single-input wrapper.

This script keeps the same downstream chemistry logic as
multi_target_design_v7_double_input.py, but restores the original
single-file multi-target entry point:

    --input-file INPUT.tsv

The input file must contain multiple targets in one table, typically
with a target column such as `target_uniprot_id` and a SMILES column
such as `molecular_smiles` or any column containing "smile".
"""

import argparse
from itertools import combinations
from multiprocessing import Pool, cpu_count

import pandas as pd
from tqdm import tqdm

import multi_target_design_v7_double_input as core


def get_args():
    parser = argparse.ArgumentParser(
        description="Multi-Target Design v7 - Single Input + Hard Filter + Pareto + Clustering"
    )
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--out-file", type=str, default="Results/Result_v7_handoff.csv")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="母体分子对的 Tanimoto 阈值，推荐 0.4-0.7",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--pareto-top-n", type=int, default=core.PARETO_TOP_N)
    parser.add_argument(
        "--cluster-similarity",
        type=float,
        default=core.CLUSTER_SIMILARITY_THRESHOLD,
        help="Butina 聚类相似度阈值（内部 distance cutoff = 1 - similarity），推荐 0.3-0.4",
    )
    parser.add_argument("--reps-per-cluster", type=int, default=core.REPRESENTATIVES_PER_CLUSTER)
    parser.add_argument("--handoff-size", type=int, default=core.HANDOFF_SIZE)
    return parser.parse_args()


def prepare_single_input_pool(input_file):
    df = core.load_input_table(input_file)
    target_col = core.find_first_existing(df.columns, core.TARGET_COLUMN_ALIASES)
    smiles_col = core.detect_smiles_column(df)

    if target_col is None:
        raise ValueError(
            "输入文件必须包含目标列。"
            f" 支持的目标列: {core.TARGET_COLUMN_ALIASES}"
        )
    if smiles_col is None:
        raise ValueError(
            "输入文件缺少可识别的 SMILES 列。"
            f" 支持列名: {core.SMILES_COLUMN_ALIASES} 或任意包含 'smile' 的列名。"
        )

    data_pool = {}
    valid_count = 0
    dropped_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing"):
        tid = str(row[target_col]).strip()
        smi = row[smiles_col]
        mol, can_smi = core.standardize_mol_worker(smi)

        if mol is None:
            dropped_count += 1
            continue

        item = {
            "Idx": idx,
            "Target_ID": tid,
            "SMILES": can_smi,
            "Mol": mol,
            "FP": core.build_fp(mol),
            "N_Atoms": mol.GetNumHeavyAtoms(),
        }
        data_pool.setdefault(tid, []).append(item)
        valid_count += 1

    for tid in data_pool:
        data_pool[tid].sort(key=lambda x: x["N_Atoms"])

    stats = {
        "valid_count": valid_count,
        "dropped_count": dropped_count,
        "target_col": target_col,
        "smiles_col": smiles_col,
    }
    return data_pool, stats


def main():
    args = get_args()
    max_cores = cpu_count()
    n_workers = args.workers if args.workers > 0 else max(1, max_cores - 2)
    output_paths = core.build_output_paths(args.out_file)

    print(f"[*] Multi-Target Design v7 | Workers: {n_workers}")
    print(f"[*] Input: {args.input_file}")
    print(f"[*] Tanimoto threshold: >= {args.threshold}")
    print(
        f"[*] Hard filters: MW=[{core.MIN_MOL_WEIGHT},{core.MAX_MOL_WEIGHT}], "
        f"HeavyAtoms>={core.MIN_HEAVY_ATOMS}, RotBonds=[{core.MIN_ROTATABLE_BONDS},{core.MAX_ROTATABLE_BONDS}], "
        f"SA<={core.SA_SCORE_CUTOFF}, QED>={core.QED_CUTOFF}"
    )
    print(
        f"[*] Post-processing: ParetoTopN={args.pareto_top_n}, "
        f"ClusterSimilarity={args.cluster_similarity} "
        f"(distance_cutoff={1.0 - args.cluster_similarity:.2f}), "
        f"RepsPerCluster={args.reps_per_cluster}, HandoffSize={args.handoff_size}"
    )

    data_pool, input_stats = prepare_single_input_pool(args.input_file)
    print(f"[*] Valid input molecules: {input_stats['valid_count']}")
    print(f"[*] Dropped during standardization: {input_stats['dropped_count']}")
    print(f"[*] Target column: {input_stats['target_col']} | SMILES column: {input_stats['smiles_col']}")

    unique_targets = sorted(data_pool.keys())
    if len(unique_targets) < 2:
        raise ValueError("输入文件中至少需要两个不同的靶点。")

    target_pairs = list(combinations(unique_targets, 2))
    print(f"[*] Target count: {len(unique_targets)} | Pair count: {len(target_pairs)}")

    all_candidate_frames = []
    pareto_pool_frames = []
    handoff_frames = []
    pair_summaries = []

    for target_a, target_b in target_pairs:
        list_a = data_pool[target_a]
        list_b = data_pool[target_b]
        pair_label = core.pair_id_of(target_a, target_b)

        print(f"\n>>> Pair: {pair_label} | nA={len(list_a)} vs nB={len(list_b)}")

        chunks_a = [list_a[i:i + args.chunk_size] for i in range(0, len(list_a), args.chunk_size)]
        tasks = [(chunk, list_b, args.threshold, (target_a, target_b)) for chunk in chunks_a]

        pair_results = []
        with Pool(processes=n_workers) as pool:
            for batch_results in tqdm(
                pool.imap_unordered(core.process_chunk, tasks),
                total=len(tasks),
                desc=f"Generate {pair_label}",
            ):
                if batch_results:
                    pair_results.extend(batch_results)

        pair_df = pd.DataFrame(pair_results)
        if pair_df.empty:
            print("   [*] No candidates generated.")
            pair_summaries.append(
                {
                    "Pair_ID": pair_label,
                    "Generated_Total": 0,
                    "Unique_After_Dedup": 0,
                    "HardFilter_Pass": 0,
                    "Pareto_Pool_Size": 0,
                    "Clusters": 0,
                    "Handoff_Selected": 0,
                }
            )
            continue

        dedup_df, clustered_df, handoff_df, summary = core.analyze_pair_results(pair_df, args)
        summary["Pair_ID"] = pair_label

        print(
            f"   [*] Generated={summary['Generated_Total']} | "
            f"Unique={summary['Unique_After_Dedup']} | "
            f"Pass={summary['HardFilter_Pass']} | "
            f"ParetoPool={summary['Pareto_Pool_Size']} | "
            f"Clusters={summary['Clusters']} | "
            f"Handoff={summary['Handoff_Selected']}"
        )

        all_candidate_frames.append(dedup_df)
        if not clustered_df.empty:
            pareto_pool_frames.append(clustered_df)
        if not handoff_df.empty:
            handoff_frames.append(handoff_df)
        pair_summaries.append(summary)

    all_candidates_df = (
        pd.concat(all_candidate_frames, ignore_index=True)
        if all_candidate_frames
        else pd.DataFrame()
    )
    pareto_pool_df = (
        pd.concat(pareto_pool_frames, ignore_index=True)
        if pareto_pool_frames
        else pd.DataFrame()
    )
    handoff_df = (
        pd.concat(handoff_frames, ignore_index=True)
        if handoff_frames
        else pd.DataFrame()
    )
    pair_summary_df = pd.DataFrame(pair_summaries)

    if not all_candidates_df.empty:
        all_candidates_df["_status_rank"] = all_candidates_df["Filter_Status"].map({"Pass": 0, "Fail": 1}).fillna(2)
        all_candidates_df = all_candidates_df.sort_values(
            by=["Pair_ID", "_status_rank", "Balance_Similarity", "Mean_Similarity", "SA_Score", "QED"],
            ascending=[True, True, False, False, True, False],
        ).drop(columns=["_status_rank"])
        all_candidates_df.to_csv(output_paths["all_candidates"], index=False)
    else:
        pd.DataFrame().to_csv(output_paths["all_candidates"], index=False)

    if not pareto_pool_df.empty:
        sort_cols = ["Pair_ID", "Pareto_Front", "Cluster_ID", "Cluster_Rank_Order"]
        pareto_pool_df = pareto_pool_df.sort_values(by=sort_cols, ascending=[True, True, True, True])
        pareto_pool_df.to_csv(output_paths["pareto_pool"], index=False)
    else:
        pd.DataFrame().to_csv(output_paths["pareto_pool"], index=False)

    if not handoff_df.empty:
        handoff_df = handoff_df.sort_values(
            by=["Pair_ID", "Handoff_Pick_Order"],
            ascending=[True, True],
        )
        handoff_df.to_csv(output_paths["handoff"], index=False)
    else:
        pd.DataFrame().to_csv(output_paths["handoff"], index=False)

    wide_delivery_df = core.build_delivery_wide_table(handoff_df)
    wide_delivery_df.to_csv(output_paths["wide_table"], index=False)

    pair_summary_df.to_csv(output_paths["pair_summary"], index=False)

    total_pass = 0 if all_candidates_df.empty else int((all_candidates_df["Filter_Status"] == "Pass").sum())
    print("\n[SUCCESS] v7 completed.")
    print(f"[*] All candidates saved to: {output_paths['all_candidates']}")
    print(f"[*] Pareto + clustered pool saved to: {output_paths['pareto_pool']}")
    print(f"[*] Final handoff saved to: {output_paths['handoff']}")
    print(f"[*] Wide delivery table saved to: {output_paths['wide_table']}")
    print(f"[*] Pair summary saved to: {output_paths['pair_summary']}")
    print(
        f"[*] Final stats | Unique candidates: {len(all_candidates_df)} | "
        f"Hard-filter pass: {total_pass} | Handoff delivered: {len(handoff_df)}"
    )


if __name__ == "__main__":
    main()
