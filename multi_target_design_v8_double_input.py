# -*- coding: utf-8 -*-
"""
Multi-Target Design v8 - double input.

Backbone:
    v7 candidate generation + hard chemistry filters + Pareto + clustering

New in v8:
    - ADMET hard red lines (AMES / hERG / DILI / BBB)
    - PLAPT affinity scoring for both targets
    - 4D Pareto optimization on score_1 / score_2 / HIA / SA_Score

Optional runtime dependencies:
    - ./System/Code/plapt
    - ./System/Code/admet
    - Optional local FASTA files for target sequence lookup
"""

import argparse
import io
import os
import sys
import warnings
from contextlib import redirect_stdout
from multiprocessing import Pool, cpu_count
from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, BRICS, DataStructs, Descriptors, Lipinski, QED, rdFMCS, rdMolDescriptors
from rdkit.ML.Cluster import Butina
from tqdm import tqdm

import multi_target_design_v7_double_input as core


SCRIPT_DIR = Path(__file__).resolve().parent
SYSTEM_CODE_DIR = SCRIPT_DIR / "System" / "Code"
if SYSTEM_CODE_DIR.exists() and str(SYSTEM_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_CODE_DIR))

rdBase.DisableLog("rdApp.error")
rdBase.DisableLog("rdApp.warning")
rdBase.DisableLog("rdApp.info")
warnings.filterwarnings("ignore")


MAX_INPUT_MOL_WEIGHT = core.MAX_INPUT_MOL_WEIGHT
MAX_INPUT_ATOMS = core.MAX_INPUT_ATOMS
MCS_TIMEOUT = core.MCS_TIMEOUT
MIN_MCS_ATOMS = core.MIN_MCS_ATOMS

MIN_MOL_WEIGHT = core.MIN_MOL_WEIGHT
MAX_MOL_WEIGHT = core.MAX_MOL_WEIGHT
MIN_HEAVY_ATOMS = core.MIN_HEAVY_ATOMS
MIN_ROTATABLE_BONDS = core.MIN_ROTATABLE_BONDS
MAX_ROTATABLE_BONDS = core.MAX_ROTATABLE_BONDS
SA_SCORE_CUTOFF = core.SA_SCORE_CUTOFF
QED_CUTOFF = core.QED_CUTOFF

PARETO_TOP_N = 500
# External parameter is a similarity threshold.
# Butina uses distance cutoff internally: distance_cutoff = 1 - similarity_threshold.
CLUSTER_SIMILARITY_THRESHOLD = 0.60
REPRESENTATIVES_PER_CLUSTER = 2
HANDOFF_SIZE = 100

TARGET_COLUMN_ALIASES = core.TARGET_COLUMN_ALIASES
SMILES_COLUMN_ALIASES = core.SMILES_COLUMN_ALIASES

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


def _ensure_local_code_path():
    """Make sure vendored System/Code packages can be imported."""
    if SYSTEM_CODE_DIR.exists() and str(SYSTEM_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(SYSTEM_CODE_DIR))


def _load_sa_model():
    return core._load_sa_model()


def calculate_sa_score(mol):
    return core.calculate_sa_score(mol)


def get_pains_catalog():
    return core.get_pains_catalog()


def check_pains_or_alerts(mol):
    return core.check_pains_or_alerts(mol)


def get_admet_model():
    global _admet_model
    if _admet_model is None:
        try:
            _ensure_local_code_path()
            import numpy
            import torch
            import argparse as _ap

            if hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals(
                    [
                        _ap.Namespace,
                        numpy.core.multiarray._reconstruct,
                        numpy.ndarray,
                        numpy.dtype,
                    ]
                )

            from admet_ai import ADMETModel

            _admet_model = ADMETModel()
            print("[ADMET] model loaded")
        except ImportError:
            print("[ADMET] package not available; ADMET red lines will be skipped")
            _admet_model = False
        except Exception as exc:
            print(f"[ADMET] model load failed: {exc}")
            _admet_model = False
    return _admet_model


def evaluate_admet(smiles):
    """
    Return (pass_filter, fail_reason, props).
    Hard red lines:
        AMES / hERG / DILI / BBB_Penetration
    """
    model = get_admet_model()

    base_props = {
        "HIA": 0.0,
        "QED": 0.0,
        "hERG": 0.0,
        "AMES": 0.0,
        "DILI": 0.0,
        "BBB": 0.0,
        "Fsp3": 0.0,
    }

    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        try:
            base_props["QED"] = round(float(QED.qed(mol)), 4)
        except Exception:
            pass
        try:
            from rdkit.Chem import rdMolDescriptors

            base_props["Fsp3"] = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 4)
        except Exception:
            pass

    if not model:
        return True, "Pass", base_props

    try:
        pred = model.predict(smiles=smiles)
    except Exception as exc:
        print(f"[ADMET] prediction failed for one molecule: {exc}")
        return True, "Pass", base_props

    reasons = []
    if float(pred.get("AMES", 0.0)) > 0.5:
        reasons.append("AMES_Toxic")
    if float(pred.get("hERG", 0.0)) > 0.5:
        reasons.append("hERG_Risk")
    if float(pred.get("DILI", 0.0)) > 0.5:
        reasons.append("DILI_Risk")
    if float(pred.get("BBB_Martini", pred.get("BBB_Penetration", 0.0))) > 0.5:
        reasons.append("BBB_Penetration")

    props = {
        "HIA": round(float(pred.get("HIA_Hou", 0.0)), 4),
        "QED": round(float(pred.get("QED", base_props["QED"])), 4),
        "hERG": round(float(pred.get("hERG", 0.0)), 4),
        "AMES": round(float(pred.get("AMES", 0.0)), 4),
        "DILI": round(float(pred.get("DILI", 0.0)), 4),
        "BBB": round(float(pred.get("BBB_Martini", pred.get("BBB_Penetration", 0.0))), 4),
        "Fsp3": round(float(pred.get("Fsp3", base_props["Fsp3"])), 4),
    }

    if reasons:
        return False, ",".join(reasons), props
    return True, "Pass", props


_admet_model = None
_plapt_instance = None


def get_plapt():
    global _plapt_instance
    if _plapt_instance is None:
        try:
            _ensure_local_code_path()
            from plapt.plapt import Plapt

            with redirect_stdout(io.StringIO()):
                _plapt_instance = Plapt()
            print("[PLAPT] model loaded")
        except ImportError:
            print("[PLAPT] package not available; affinity scores will be zero")
            _plapt_instance = False
        except Exception as exc:
            print(f"[PLAPT] model load failed: {exc}")
            _plapt_instance = False
    return _plapt_instance


def predict_affinity_batch(smiles_list, target_seq):
    if not target_seq:
        return [0.0] * len(smiles_list)

    plapt = get_plapt()
    if not plapt:
        return [0.0] * len(smiles_list)

    try:
        sequences = [target_seq] * len(smiles_list)
        results = plapt.predict_affinity(sequences, smiles_list)
        values = []
        for result in results:
            if isinstance(result, dict):
                value = result.get("affinity", next(iter(result.values()), 0.0))
            else:
                value = result
            values.append(round(float(value), 4))
        return values
    except Exception as exc:
        print(f"[PLAPT] batch prediction failed: {exc}")
        return [0.0] * len(smiles_list)


def get_target_sequence(uniprot_id, local_fasta_path=None):
    sequence = ""

    if local_fasta_path and os.path.exists(local_fasta_path):
        with open(local_fasta_path, "r", encoding="utf-8", errors="ignore") as handle:
            found = False
            for line in handle:
                if line.startswith(">"):
                    if f"|{uniprot_id}|" in line or line.split()[0].endswith(uniprot_id):
                        found = True
                        continue
                    if found:
                        break
                if found:
                    sequence += line.strip()

    if not sequence and uniprot_id:
        try:
            url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
            resp = requests.get(url, timeout=15)
            if resp.ok:
                sequence = "".join(resp.text.splitlines()[1:])
        except Exception as exc:
            print(f"[UniProt] fetch failed for {uniprot_id}: {exc}")

    return sequence


def build_fp(mol):
    return core.build_fp(mol)


def safe_smiles(mol):
    return core.safe_smiles(mol)


def standardize_mol_worker(smi):
    return core.standardize_mol_worker(smi)


def pair_id_of(target_a, target_b):
    return core.pair_id_of(target_a, target_b)


def dominates(row_i, row_j):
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
        by=[
            "Pareto_Front",
            "Score_1",
            "Score_2",
            "HIA",
            "SA_Score",
            "Affinity_Balance",
            "QED",
        ],
        ascending=[True, False, False, False, True, False, False],
    ).reset_index(drop=True)


def pick_cluster_representatives(df, reps_per_cluster, handoff_size):
    if df.empty:
        return df

    cluster_groups = {}
    cluster_order = []

    for cluster_id, cluster_df in df.groupby("Cluster_ID", sort=False):
        ordered = cluster_df.sort_values(
            by=[
                "Pareto_Front",
                "Score_1",
                "Score_2",
                "HIA",
                "SA_Score",
            ],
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


def run_admet_filter(pass_df):
    if pass_df.empty:
        return pass_df

    smiles_list = pass_df["Design_SMILES"].tolist()
    hia_vals, qed_vals, herg_vals, ames_vals, dili_vals, bbb_vals, fsp3_vals = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    statuses = []
    reasons = []

    for smi in tqdm(smiles_list, desc="ADMET"):
        ok, reason, props = evaluate_admet(smi)
        statuses.append("Pass" if ok else "Fail")
        reasons.append("" if ok else reason)
        hia_vals.append(props.get("HIA", 0.0))
        qed_vals.append(props.get("QED", 0.0))
        herg_vals.append(props.get("hERG", 0.0))
        ames_vals.append(props.get("AMES", 0.0))
        dili_vals.append(props.get("DILI", 0.0))
        bbb_vals.append(props.get("BBB", 0.0))
        fsp3_vals.append(props.get("Fsp3", 0.0))

    out = pass_df.copy()
    out["ADMET_Status"] = statuses
    out["ADMET_Reason"] = reasons
    out["HIA"] = hia_vals
    out["ADMET_QED"] = qed_vals
    out["hERG_prob"] = herg_vals
    out["AMES_prob"] = ames_vals
    out["DILI_prob"] = dili_vals
    out["BBB_prob"] = bbb_vals
    out["Fsp3"] = fsp3_vals
    return out


def run_affinity_scoring(pass_df, seq_a, seq_b):
    if pass_df.empty:
        return pass_df

    smiles_list = pass_df["Design_SMILES"].tolist()
    score_1 = predict_affinity_batch(smiles_list, seq_a)
    score_2 = predict_affinity_batch(smiles_list, seq_b)

    out = pass_df.copy()
    out["Score_1"] = score_1
    out["Score_2"] = score_2
    out["Affinity_Balance"] = [min(a, b) for a, b in zip(score_1, score_2)]
    out["Affinity_Diff"] = [abs(a - b) for a, b in zip(score_1, score_2)]
    return out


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
    if df.empty:
        return pd.DataFrame(columns=DELIVERY_WIDE_COLUMNS)

    wide = df.copy()
    selected = [col for col in DELIVERY_WIDE_COLUMNS if col in wide.columns]
    return wide[selected].copy()


def get_args():
    parser = argparse.ArgumentParser(
        description="Multi-Target Design v8 - double input + ADMET + PLAPT + Pareto"
    )
    parser.add_argument(
        "--input-files",
        nargs=2,
        required=True,
        metavar=("FILE_A", "FILE_B"),
        help="Two input tables, one for each target source.",
    )
    parser.add_argument("--out-file", type=str, default="Output/Result_v8_handoff.csv")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Tanimoto threshold for parent pair screening.",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--pareto-top-n", type=int, default=PARETO_TOP_N)
    parser.add_argument(
        "--cluster-similarity",
        type=float,
        default=CLUSTER_SIMILARITY_THRESHOLD,
        help="Butina clustering similarity threshold (internal distance cutoff = 1 - similarity).",
    )
    parser.add_argument("--reps-per-cluster", type=int, default=REPRESENTATIVES_PER_CLUSTER)
    parser.add_argument("--handoff-size", type=int, default=HANDOFF_SIZE)
    parser.add_argument(
        "--uniprot-a",
        type=str,
        default="",
        help="Optional UniProt ID for target A sequence lookup. Falls back to inferred target label.",
    )
    parser.add_argument(
        "--uniprot-b",
        type=str,
        default="",
        help="Optional UniProt ID for target B sequence lookup. Falls back to inferred target label.",
    )
    parser.add_argument(
        "--fasta-a",
        type=str,
        default="",
        help="Optional local FASTA file for target A sequence lookup.",
    )
    parser.add_argument(
        "--fasta-b",
        type=str,
        default="",
        help="Optional local FASTA file for target B sequence lookup.",
    )
    return parser.parse_args()


def _annotate_final_status(df):
    out = df.copy()
    chem_pass = out["Filter_Status"].eq("Pass")
    admet_pass = out["ADMET_Status"].eq("Pass")
    out["Final_Status"] = "Fail"
    out.loc[chem_pass & admet_pass, "Final_Status"] = "Pass"
    return out


def _sort_all_candidates(df):
    if df.empty:
        return df

    out = df.copy()
    out["_final_rank"] = out["Final_Status"].map({"Pass": 0, "Fail": 1}).fillna(2)
    out["_admet_rank"] = out["ADMET_Status"].map({"Pass": 0, "Fail": 1}).fillna(2)
    out = out.sort_values(
        by=[
            "Pair_ID",
            "_final_rank",
            "_admet_rank",
            "Score_1",
            "Score_2",
            "Affinity_Balance",
            "HIA",
            "SA_Score",
            "QED",
        ],
        ascending=[True, True, True, False, False, False, False, True, False],
    ).drop(columns=["_final_rank", "_admet_rank"])
    return out


def analyze_pair_results(pair_df, args, seq_a, seq_b):
    if pair_df.empty:
        empty_summary = {
            "Pair_ID": "",
            "Generated_Total": 0,
            "Unique_After_Dedup": 0,
            "Chem_Pass": 0,
            "ADMET_Pass": 0,
            "Pareto_Pool_Size": 0,
            "Clusters": 0,
            "Handoff_Selected": 0,
        }
        return pair_df, pair_df, pair_df, empty_summary

    pair_id = pair_df["Pair_ID"].iloc[0]

    dedup_df = core.deduplicate_pair_results(pair_df)
    dedup_df["_chem_rank"] = dedup_df["Filter_Status"].map({"Pass": 0, "Fail": 1}).fillna(2)
    dedup_df = dedup_df.sort_values(
        by=["_chem_rank", "Score_1" if "Score_1" in dedup_df.columns else "Balance_Similarity"],
        ascending=[True, True],
    ).drop(columns=["_chem_rank"], errors="ignore").reset_index(drop=True)

    chem_pass_df = dedup_df[dedup_df["Filter_Status"] == "Pass"].copy()
    if chem_pass_df.empty:
        annotated = dedup_df.copy()
        annotated["ADMET_Status"] = "NotRun"
        annotated["ADMET_Reason"] = ""
        annotated["HIA"] = 0.0
        annotated["ADMET_QED"] = annotated.get("QED", 0.0)
        annotated["hERG_prob"] = 0.0
        annotated["AMES_prob"] = 0.0
        annotated["DILI_prob"] = 0.0
        annotated["BBB_prob"] = 0.0
        annotated["Fsp3"] = 0.0
        annotated["Score_1"] = 0.0
        annotated["Score_2"] = 0.0
        annotated["Affinity_Balance"] = 0.0
        annotated["Affinity_Diff"] = 0.0
        annotated = _annotate_final_status(annotated)
        summary = {
            "Pair_ID": pair_id,
            "Generated_Total": len(pair_df),
            "Unique_After_Dedup": len(dedup_df),
            "Chem_Pass": 0,
            "ADMET_Pass": 0,
            "Pareto_Pool_Size": 0,
            "Clusters": 0,
            "Handoff_Selected": 0,
        }
        return annotated, annotated.iloc[0:0], annotated.iloc[0:0], summary

    admet_df = run_admet_filter(chem_pass_df)
    scored_df = run_affinity_scoring(admet_df, seq_a, seq_b)
    scored_df = _annotate_final_status(scored_df)

    annotated = dedup_df.copy()
    for col in [
        "ADMET_Status",
        "ADMET_Reason",
        "HIA",
        "ADMET_QED",
        "hERG_prob",
        "AMES_prob",
        "DILI_prob",
        "BBB_prob",
        "Fsp3",
        "Score_1",
        "Score_2",
        "Affinity_Balance",
        "Affinity_Diff",
        "Final_Status",
    ]:
        if col not in annotated.columns:
            annotated[col] = pd.NA

    for col in scored_df.columns:
        annotated.loc[scored_df.index, col] = scored_df[col]
    annotated = _annotate_final_status(annotated)
    annotated = _sort_all_candidates(annotated)

    final_pass_df = annotated[annotated["Final_Status"] == "Pass"].copy().reset_index(drop=True)
    if final_pass_df.empty:
        summary = {
            "Pair_ID": pair_id,
            "Generated_Total": len(pair_df),
            "Unique_After_Dedup": len(dedup_df),
            "Chem_Pass": len(chem_pass_df),
            "ADMET_Pass": 0,
            "Pareto_Pool_Size": 0,
            "Clusters": 0,
            "Handoff_Selected": 0,
        }
        return annotated, final_pass_df, final_pass_df, summary

    pareto_df = assign_pareto_fronts(final_pass_df)
    pareto_df = sort_for_pareto_priority(pareto_df)
    pareto_df["Pareto_Rank_Order"] = range(1, len(pareto_df) + 1)

    top_n = min(args.pareto_top_n, len(pareto_df))
    pareto_pool_df = pareto_df.head(top_n).copy().reset_index(drop=True)
    pareto_pool_df = core.cluster_by_butina(pareto_pool_df, similarity_threshold=args.cluster_similarity)
    pareto_pool_df = sort_for_pareto_priority(pareto_pool_df)
    pareto_pool_df["Cluster_Rank_Order"] = range(1, len(pareto_pool_df) + 1)

    handoff_df = pick_cluster_representatives(
        pareto_pool_df,
        reps_per_cluster=args.reps_per_cluster,
        handoff_size=args.handoff_size,
    )

    summary = {
        "Pair_ID": pair_id,
        "Generated_Total": len(pair_df),
        "Unique_After_Dedup": len(dedup_df),
        "Chem_Pass": len(chem_pass_df),
        "ADMET_Pass": len(final_pass_df),
        "Pareto_Pool_Size": len(pareto_pool_df),
        "Clusters": pareto_pool_df["Cluster_ID"].nunique(),
        "Handoff_Selected": len(handoff_df),
    }
    return annotated, pareto_pool_df, handoff_df, summary


def prepare_pair_sequences(args, target_a, target_b):
    uniprot_a = args.uniprot_a or target_a
    uniprot_b = args.uniprot_b or target_b

    seq_a = get_target_sequence(uniprot_a, args.fasta_a or None)
    seq_b = get_target_sequence(uniprot_b, args.fasta_b or None)

    if not seq_a:
        print(f"[WARN] Target A sequence not found for: {uniprot_a}")
    if not seq_b:
        print(f"[WARN] Target B sequence not found for: {uniprot_b}")

    return seq_a, seq_b


def main():
    args = get_args()
    max_cores = cpu_count()
    n_workers = args.workers if args.workers > 0 else max(1, max_cores - 2)
    output_paths = build_output_paths(args.out_file)
    file_a, file_b = args.input_files

    print(f"[*] Multi-Target Design v8 | Workers: {n_workers}")
    print(f"[*] Input A: {file_a}")
    print(f"[*] Input B: {file_b}")
    print(f"[*] Tanimoto threshold: >= {args.threshold}")
    print(
        f"[*] Hard filters: MW=[{MIN_MOL_WEIGHT},{MAX_MOL_WEIGHT}], "
        f"HeavyAtoms>={MIN_HEAVY_ATOMS}, RotBonds=[{MIN_ROTATABLE_BONDS},{MAX_ROTATABLE_BONDS}], "
        f"SA<={SA_SCORE_CUTOFF}, QED>={QED_CUTOFF}"
    )
    print(
        f"[*] Post-processing: ParetoTopN={args.pareto_top_n}, "
        f"ClusterSimilarity={args.cluster_similarity} "
        f"(distance_cutoff={1.0 - args.cluster_similarity:.2f}), "
        f"RepsPerCluster={args.reps_per_cluster}, HandoffSize={args.handoff_size}"
    )

    data_pool, input_stats = core.prepare_dual_input_pool(args.input_files)
    target_a = input_stats["target_a"]
    target_b = input_stats["target_b"]
    seq_a, seq_b = prepare_pair_sequences(args, target_a, target_b)

    if input_stats["valid_a"] == 0 or input_stats["valid_b"] == 0:
        raise ValueError(
            "At least one input file has no valid molecules after standardization. "
            f"valid_a={input_stats['valid_a']}, valid_b={input_stats['valid_b']}"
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

    list_a = data_pool[target_a]
    list_b = data_pool[target_b]
    pair_label = pair_id_of(target_a, target_b)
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
        empty = pd.DataFrame()
        empty.to_csv(output_paths["all_candidates"], index=False)
        empty.to_csv(output_paths["pareto_pool"], index=False)
        empty.to_csv(output_paths["handoff"], index=False)
        empty.to_csv(output_paths["wide_table"], index=False)
        empty.to_csv(output_paths["pair_summary"], index=False)
        print("[*] No candidates generated.")
        return

    all_candidates_df, pareto_pool_df, handoff_df, summary = analyze_pair_results(
        pair_df, args, seq_a, seq_b
    )

    print(
        f"   [*] Generated={summary['Generated_Total']} | "
        f"Unique={summary['Unique_After_Dedup']} | "
        f"ChemPass={summary['Chem_Pass']} | "
        f"ADMETPass={summary['ADMET_Pass']} | "
        f"ParetoPool={summary['Pareto_Pool_Size']} | "
        f"Clusters={summary['Clusters']} | "
        f"Handoff={summary['Handoff_Selected']}"
    )

    all_candidates_df.to_csv(output_paths["all_candidates"], index=False)
    pareto_pool_df.to_csv(output_paths["pareto_pool"], index=False)
    handoff_df.to_csv(output_paths["handoff"], index=False)
    build_delivery_wide_table(handoff_df).to_csv(output_paths["wide_table"], index=False)

    pair_summary_df = pd.DataFrame([summary])
    pair_summary_df.to_csv(output_paths["pair_summary"], index=False)

    print("\n[SUCCESS] v8 completed.")
    print(f"[*] All candidates saved to: {output_paths['all_candidates']}")
    print(f"[*] Pareto + clustered pool saved to: {output_paths['pareto_pool']}")
    print(f"[*] Final handoff saved to: {output_paths['handoff']}")
    print(f"[*] Wide delivery table saved to: {output_paths['wide_table']}")
    print(f"[*] Pair summary saved to: {output_paths['pair_summary']}")
    print(
        f"[*] Final stats | Unique candidates: {len(all_candidates_df)} | "
        f"Final pass: {summary['ADMET_Pass']} | Handoff delivered: {len(handoff_df)}"
    )


if __name__ == "__main__":
    main()
