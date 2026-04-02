# -*- coding: utf-8 -*-
import argparse
from multiprocessing import Pool, cpu_count

import pandas as pd
from tqdm import tqdm

import multi_target_design_v7_double_input as core

VERSION_LABEL = "v7.1"
ORIGINAL_DESIGN_ENGINE = core.design_engine


def _count_dummy_atoms(mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0)


def _score_brics_fragment(frag):
    return (
        _count_dummy_atoms(frag),
        frag.GetNumHeavyAtoms(),
        -core.Descriptors.NumRotatableBonds(frag),
        -core.Lipinski.RingCount(frag),
    )


def _collect_brics_fragments(mol):
    frags = list(core.BRICS.BRICSDecompose(mol, returnMols=True))
    filtered = []
    for frag in frags:
        if frag is None or frag.GetNumAtoms() == 0:
            continue
        if _count_dummy_atoms(frag) == 0:
            continue
        filtered.append(frag)
    return filtered


def _rank_brics_fragments(frags, limit=3):
    ranked = sorted(frags, key=_score_brics_fragment, reverse=True)
    return ranked[:limit]


def _sanitize_candidate(mol):
    try:
        core.Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def _gather_brics_products(seed_frags, reagent_frags, max_products=20):
    products = []
    seen = set()

    if not seed_frags or not reagent_frags:
        return products

    for seed in seed_frags:
        try:
            gen = core.BRICS.BRICSBuild(
                reagent_frags,
                seeds=[seed],
                onlyCompleteMols=True,
                uniquify=True,
                scrambleReagents=False,
                maxDepth=1,
            )
            for prod in gen:
                if prod is None:
                    continue
                prod = _sanitize_candidate(prod)
                if prod is None:
                    continue
                smi = core.Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True)
                if smi in seen:
                    continue
                seen.add(smi)
                products.append(prod)
                if len(products) >= max_products:
                    return products
        except Exception:
            continue

    return products


def _pick_best_brics_product(products, mol_a, mol_b):
    if not products:
        return None

    fp_a = core.build_fp(mol_a)
    fp_b = core.build_fp(mol_b)

    ranked = []
    for prod in products:
        try:
            props = core.calculate_props(prod)
            if props.get("RotBonds", 999) > core.MAX_ROTATABLE_BONDS:
                continue
            fp_p = core.build_fp(prod)
            sim_a = core.DataStructs.TanimotoSimilarity(fp_p, fp_a)
            sim_b = core.DataStructs.TanimotoSimilarity(fp_p, fp_b)
            ranked.append(
                (
                    min(sim_a, sim_b),
                    (sim_a + sim_b) / 2.0,
                    -props.get("SA_Score", 10.0),
                    props.get("QED", 0.0),
                    -props.get("RotBonds", 0),
                    core.Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True),
                    prod,
                )
            )
        except Exception:
            continue

    if not ranked:
        return None

    ranked.sort(
        key=lambda x: (
            x[0],
            x[1],
            x[2],
            x[3],
            x[4],
            x[5],
        ),
        reverse=True,
    )
    return ranked[0][-1]


def _generate_brics_linker(mol_a, mol_b):
    frags_a = _rank_brics_fragments(_collect_brics_fragments(mol_a), limit=3)
    frags_b = _rank_brics_fragments(_collect_brics_fragments(mol_b), limit=3)

    candidates = []
    candidates.extend(_gather_brics_products(frags_a[:2], frags_b, max_products=20))
    candidates.extend(_gather_brics_products(frags_b[:2], frags_a, max_products=20))

    # 去掉与任一母体完全相同的结果
    parent_smis = {
        core.Chem.MolToSmiles(mol_a, isomericSmiles=True, canonical=True),
        core.Chem.MolToSmiles(mol_b, isomericSmiles=True, canonical=True),
    }
    filtered = []
    for prod in candidates:
        smi = core.Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True)
        if smi in parent_smis:
            continue
        filtered.append(prod)

    best = _pick_best_brics_product(filtered, mol_a, mol_b)
    if best is not None:
        return best, "Fragment_Linker_BRICS"

    return None, "BRICSBuild_failed"


def design_engine(mol_a, mol_b, strategy="MCS"):
    if strategy != "Linker":
        return ORIGINAL_DESIGN_ENGINE(mol_a, mol_b, strategy=strategy)

    # 先走 BRICSBuild，再回退到原有单键拼接，保证既更化学合理又不至于过度丢候选。
    mol_des, note = _generate_brics_linker(mol_a, mol_b)
    if mol_des is not None:
        return mol_des, note

    return ORIGINAL_DESIGN_ENGINE(mol_a, mol_b, strategy=strategy)


core.design_engine = design_engine


def get_args():
    parser = argparse.ArgumentParser(
        description="Multi-Target Design v7.1 - Double Input + Hard Filter + Pareto + Clustering"
    )
    parser.add_argument(
        "--input-files",
        nargs=2,
        required=True,
        metavar=("FILE_A", "FILE_B"),
        help="输入两个文件，分别对应两个靶点数据源（v4 风格）",
    )
    parser.add_argument(
        "--out-file",
        type=str,
        default="Output/v7.1/Result_v7.1_double_handoff.csv",
    )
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
        help="Butina 聚类的相似度阈值，推荐 0.3-0.4",
    )
    parser.add_argument("--reps-per-cluster", type=int, default=core.REPRESENTATIVES_PER_CLUSTER)
    parser.add_argument("--handoff-size", type=int, default=core.HANDOFF_SIZE)
    return parser.parse_args()


def main():
    args = get_args()
    max_cores = cpu_count()
    n_workers = args.workers if args.workers > 0 else max(1, max_cores - 2)
    output_paths = core.build_output_paths(args.out_file)
    file_a, file_b = args.input_files

    print(f"[*] Multi-Target Design {VERSION_LABEL} | Workers: {n_workers}")
    print(f"[*] Input A: {file_a}")
    print(f"[*] Input B: {file_b}")
    print(f"[*] Tanimoto threshold: >= {args.threshold}")
    print(
        f"[*] Hard filters: MW=[{core.MIN_MOL_WEIGHT},{core.MAX_MOL_WEIGHT}], "
        f"HeavyAtoms>={core.MIN_HEAVY_ATOMS}, RotBonds=[{core.MIN_ROTATABLE_BONDS},{core.MAX_ROTATABLE_BONDS}], "
        f"SA<={core.SA_SCORE_CUTOFF}, QED>={core.QED_CUTOFF}"
    )
    print(
        f"[*] Post-processing: ParetoTopN={args.pareto_top_n}, "
        f"ClusterSimilarity={args.cluster_similarity}, "
        f"RepsPerCluster={args.reps_per_cluster}, HandoffSize={args.handoff_size}"
    )

    data_pool, input_stats = core.prepare_dual_input_pool(args.input_files)
    target_a = input_stats["target_a"]
    target_b = input_stats["target_b"]

    if input_stats["valid_a"] == 0 or input_stats["valid_b"] == 0:
        raise ValueError(
            "至少有一个输入文件在标准化后无有效分子，无法继续计算。"
            f" valid_a={input_stats['valid_a']}, valid_b={input_stats['valid_b']}"
        )

    print(
        f"[*] Target A={target_a} | valid={input_stats['valid_a']} | "
        f"dropped={input_stats['drop_a']} | smiles_col={input_stats['smiles_col_a']}"
    )
    print(
        f"[*] Target B={target_b} | valid={input_stats['valid_b']} | "
        f"dropped={input_stats['drop_b']} | smiles_col={input_stats['smiles_col_b']}"
    )
    print("[*] Target count: 2 | Pair count: 1")

    all_candidate_frames = []
    pareto_pool_frames = []
    handoff_frames = []
    pair_summaries = []

    list_a = data_pool[target_a]
    list_b = data_pool[target_b]
    pair_label = core.pair_id_of(target_a, target_b)

    print(f"\n>>> Pair: {pair_label} | nA={len(list_a)} vs nB={len(list_b)}")

    chunks_a = [list_a[i : i + args.chunk_size] for i in range(0, len(list_a), args.chunk_size)]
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
    else:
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
        handoff_df = handoff_df.sort_values(by=["Pair_ID", "Handoff_Pick_Order"], ascending=[True, True])
        handoff_df.to_csv(output_paths["handoff"], index=False)
    else:
        pd.DataFrame().to_csv(output_paths["handoff"], index=False)

    wide_delivery_df = core.build_delivery_wide_table(handoff_df)
    wide_delivery_df.to_csv(output_paths["wide_table"], index=False)
    pair_summary_df.to_csv(output_paths["pair_summary"], index=False)

    total_pass = 0 if all_candidates_df.empty else int((all_candidates_df["Filter_Status"] == "Pass").sum())
    print("\n[SUCCESS] v7.1 completed.")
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
