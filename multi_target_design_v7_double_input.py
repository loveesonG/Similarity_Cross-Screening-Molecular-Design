# -*- coding: utf-8 -*-
import argparse
from multiprocessing import Pool, cpu_count
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, BRICS, Descriptors, Lipinski, rdFMCS, rdMolDescriptors
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

try:
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
except Exception:  # pragma: no cover - depends on RDKit build
    FilterCatalog = None
    FilterCatalogParams = None

# ==========================================
# [配置] RDKit 日志静音
# ==========================================
rdBase.DisableLog("rdApp.error")
rdBase.DisableLog("rdApp.warning")
rdBase.DisableLog("rdApp.info")

# ==========================================
# [关键配置] 输入分子预过滤
# ==========================================
MAX_INPUT_MOL_WEIGHT = 850
MAX_INPUT_ATOMS = 60
MCS_TIMEOUT = 1
MIN_MCS_ATOMS = 6

# ==========================================
# [硬过滤] 对接友好 + 成药性 + 可合成性
# ==========================================
MIN_MOL_WEIGHT = 250
MAX_MOL_WEIGHT = 800
MIN_HEAVY_ATOMS = 15
MIN_ROTATABLE_BONDS = 2
MAX_ROTATABLE_BONDS = 10
SA_SCORE_CUTOFF = 4.0
QED_CUTOFF = 0.50

# ==========================================
# [后处理] Pareto + 聚类交付
# ==========================================
PARETO_TOP_N = 500
# External parameter is a similarity threshold.
# Butina uses distance cutoff internally: distance_cutoff = 1 - similarity_threshold.
CLUSTER_SIMILARITY_THRESHOLD = 0.35
REPRESENTATIVES_PER_CLUSTER = 2
HANDOFF_SIZE = 100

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

FP_RADIUS = 2
FP_NBITS = 1024

FALLBACK_STRUCTURAL_ALERTS = {
    "PAINS_Quinone": "[#6](=[#8])[#6][#6](=[#8])",
    "Acyl_halide": "C(=O)[Cl,Br,I]",
    "Peroxide": "OO",
    "Isocyanate": "N=C=O",
    "Nitro_group": "[N+](=O)[O-]",
    "Michael_Acceptor": "C=CC(=O)[!O;!N]",
    "Aldehyde": "[CX3H1](=O)[#6]",
}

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

remover = SaltRemover()
_fscores = None
_pains_catalog = None
_fallback_alert_patterns = None


def _load_sa_model():
    """加载 SA Score 片段频率表，失败时返回 None。"""
    try:
        from rdkit.Chem import RDConfig
        import gzip
        import os
        import pickle

        sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score", "fpscores.pkl.gz")
        with gzip.open(sa_path) as f:
            data = pickle.load(f)

        out_dict = {}
        for item in data:
            for i in range(1, len(item)):
                out_dict[item[i]] = float(item[0])
        return out_dict
    except Exception:
        return None


def get_sa_model():
    global _fscores
    if _fscores is None:
        _fscores = _load_sa_model()
    return _fscores


def calculate_sa_score(mol):
    """
    计算 SA Score。
    1 = 易合成，10 = 难合成。
    若官方模型无法加载，则退回 BertzCT 代理分数。
    """
    fscores = get_sa_model()
    if fscores is None:
        ct = Descriptors.BertzCT(mol)
        return round(min(10.0, max(1.0, 1.0 + ct / 300.0)), 2)

    try:
        import math

        fp = AllChem.GetMorganFingerprint(mol, FP_RADIUS)
        fps = fp.GetNonzeroElements()
        score1 = sum(fscores.get(bit, -4.0) * count for bit, count in fps.items())
        score1 /= float(max(1, mol.GetNumAtoms()))

        ri = mol.GetRingInfo()
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        n_bridged = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        ring_penalty = sum(1 for ring in ri.AtomRings() if len(ring) > 6)
        score2 = 0.0 - n_spiro - n_bridged - ring_penalty

        n_stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        score3 = 0.0 - math.log10(n_stereo + 1)

        n_atoms = mol.GetNumAtoms()
        score4 = 0.0 - math.log10(n_atoms) if n_atoms > 45 else 0.0

        sa = score1 + score2 + score3 + score4
        sa = 11.0 - (sa + 5.0) / 1.5
        sa = min(10.0, max(1.0, sa))
        return round(sa, 2)
    except Exception:
        ct = Descriptors.BertzCT(mol)
        return round(min(10.0, max(1.0, 1.0 + ct / 300.0)), 2)


def get_pains_catalog():
    global _pains_catalog
    if _pains_catalog is not None:
        return _pains_catalog

    if FilterCatalog is None or FilterCatalogParams is None:
        _pains_catalog = False
        return _pains_catalog

    try:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
        _pains_catalog = FilterCatalog(params)
    except Exception:
        _pains_catalog = False
    return _pains_catalog


def get_fallback_alert_patterns():
    global _fallback_alert_patterns
    if _fallback_alert_patterns is None:
        patterns = {}
        for name, smarts in FALLBACK_STRUCTURAL_ALERTS.items():
            patt = Chem.MolFromSmarts(smarts)
            if patt is not None:
                patterns[name] = patt
        _fallback_alert_patterns = patterns
    return _fallback_alert_patterns


def check_pains_or_alerts(mol):
    """优先使用 RDKit PAINS catalog；不可用时退回简化结构警报。"""
    pains_catalog = get_pains_catalog()
    if pains_catalog:
        try:
            entry = pains_catalog.GetFirstMatch(mol)
            if entry is not None:
                return False, f"PAINS:{entry.GetDescription()}"
            return True, "Pass"
        except Exception:
            pass

    hits = []
    for name, patt in get_fallback_alert_patterns().items():
        if mol.HasSubstructMatch(patt):
            hits.append(name)

    if hits:
        return False, "FallbackAlert:" + ";".join(hits)
    return True, "Pass"


def build_fp(mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_NBITS)


def safe_smiles(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def standardize_mol_worker(smi):
    if pd.isna(smi):
        return None, None

    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return None, None

        if mol.GetNumHeavyAtoms() > MAX_INPUT_ATOMS:
            return None, None

        mol = remover.StripMol(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None, None

        if Descriptors.MolWt(mol) > MAX_INPUT_MOL_WEIGHT:
            return None, None

        Chem.SanitizeMol(mol)
        can_smi = safe_smiles(mol)
        if not can_smi:
            return None, None

        clean_mol = Chem.MolFromSmiles(can_smi)
        return clean_mol, can_smi
    except Exception:
        return None, None


def get_connected_largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    return sorted(frags, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]


def strip_dummy_atoms(mol):
    try:
        mol = Chem.Mol(mol)
        dummy = Chem.MolFromSmarts("[#0]")
        clean = Chem.DeleteSubstructs(mol, dummy)
        clean = get_connected_largest_fragment(clean)
        if clean is None or clean.GetNumAtoms() == 0:
            return None
        Chem.SanitizeMol(clean)
        return clean
    except Exception:
        return None


def calculate_props(mol):
    if mol is None:
        return {}

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rot = Descriptors.NumRotatableBonds(mol)
    heavy = mol.GetNumHeavyAtoms()
    lip_viol = sum([mw > 500, logp > 5, hbd > 5, hba > 10])

    return {
        "SA_Score": calculate_sa_score(mol),
        "MW": round(mw, 2),
        "LogP": round(logp, 2),
        "QED": round(Descriptors.qed(mol), 3),
        "HBD": hbd,
        "HBA": hba,
        "TPSA": round(Descriptors.TPSA(mol), 2),
        "Lipinski_Violations": lip_viol,
        "RotBonds": rot,
        "HeavyAtoms": heavy,
    }


def try_embed_3d(mol):
    try:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.maxAttempts = 10
        res = AllChem.EmbedMolecule(mol_h, params)
        return res == 0
    except Exception:
        return False


def validate_designed_mol(mol, props=None):
    """按工作流执行硬性门槛过滤。"""
    if mol is None:
        return False, "NoneMolecule"

    try:
        smi = safe_smiles(mol)
        check = Chem.MolFromSmiles(smi)
        if check is None:
            return False, "InvalidSMILES"
        mol = check
    except Exception:
        return False, "SMILESError"

    props = props or calculate_props(mol)
    mw = props.get("MW", 0.0)
    qed = props.get("QED", 0.0)
    sa = props.get("SA_Score", 10.0)
    rb = props.get("RotBonds", 999)
    heavy = props.get("HeavyAtoms", 0)

    if heavy < MIN_HEAVY_ATOMS:
        return False, f"TooSmall_HeavyAtoms<{MIN_HEAVY_ATOMS}"
    if mw < MIN_MOL_WEIGHT:
        return False, f"TooSmall_MW<{MIN_MOL_WEIGHT}"
    if mw > MAX_MOL_WEIGHT:
        return False, f"TooBig_MW>{MAX_MOL_WEIGHT}"
    if rb < MIN_ROTATABLE_BONDS:
        return False, f"TooRigid_RotBonds<{MIN_ROTATABLE_BONDS}"
    if rb > MAX_ROTATABLE_BONDS:
        return False, f"TooFlexible_RotBonds>{MAX_ROTATABLE_BONDS}"
    if sa > SA_SCORE_CUTOFF:
        return False, f"SA_Score>{SA_SCORE_CUTOFF}"
    if qed < QED_CUTOFF:
        return False, f"QED<{QED_CUTOFF}"

    is_safe, alert_msg = check_pains_or_alerts(mol)
    if not is_safe:
        return False, alert_msg

    if not try_embed_3d(mol):
        return False, "Invalid3DGeometry"

    return True, "Pass"


def get_murcko_scaffold_smiles(mol):
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return ""
        return safe_smiles(scaffold)
    except Exception:
        return ""


def extract_mcs_fragment(mol, core_query):
    match = mol.GetSubstructMatch(core_query)
    if not match:
        return None

    try:
        frag_smi = Chem.MolFragmentToSmiles(
            mol,
            atomsToUse=list(match),
            isomericSmiles=True,
            canonical=True,
        )
        frag = Chem.MolFromSmiles(frag_smi)
        if frag is None:
            return None
        Chem.SanitizeMol(frag)
        return frag
    except Exception:
        return None


def pick_attachment_atom(mol):
    """寻找一个带隐式价的连接位点，尽量选择非环且保留 H 的原子。"""
    candidates = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            continue
        free_valence = atom.GetImplicitValence()
        if free_valence <= 0:
            continue
        score = (
            1 if not atom.IsInRing() else 0,
            atom.GetTotalNumHs(),
            1 if atom.GetAtomicNum() == 6 else 0,
            -atom.GetDegree(),
        )
        candidates.append((score, atom.GetIdx()))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    return candidates[0][1]


def link_fragments_with_single_bond(frag_a, frag_b):
    idx_a = pick_attachment_atom(frag_a)
    idx_b = pick_attachment_atom(frag_b)
    if idx_a is None or idx_b is None:
        return None

    try:
        combo = Chem.CombineMols(frag_a, frag_b)
        rw = Chem.RWMol(combo)
        offset = frag_a.GetNumAtoms()
        rw.AddBond(idx_a, idx_b + offset, Chem.BondType.SINGLE)
        merged = rw.GetMol()
        Chem.SanitizeMol(merged)
        return merged
    except Exception:
        return None


def design_engine(mol_a, mol_b, strategy="MCS"):
    """
    设计引擎:
    1. MCS / Scaffold_Merge: 提取公共骨架作为高保守候选
    2. Linker / Fragment_Linker: BRICS 拆分后拼接最大碎片
    """
    try:
        if strategy == "MCS":
            mcs = rdFMCS.FindMCS(
                [mol_a, mol_b],
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=MCS_TIMEOUT,
            )
            if mcs.numAtoms < MIN_MCS_ATOMS:
                return None, "MCS_too_small"

            core_query = Chem.MolFromSmarts(mcs.smartsString)
            if core_query is None:
                return None, "MCS_invalid_smarts"

            frag_a = extract_mcs_fragment(mol_a, core_query)
            frag_b = extract_mcs_fragment(mol_b, core_query)
            for frag in (frag_a, frag_b):
                if frag is not None:
                    return frag, "Scaffold_Merge"
            return None, "MCS_extract_failed"

        if strategy == "Linker":
            frags_a = list(BRICS.BRICSDecompose(mol_a, returnMols=True))
            frags_b = list(BRICS.BRICSDecompose(mol_b, returnMols=True))
            if not frags_a or not frags_b:
                return None, "BRICS_empty"

            clean_frags_a = [strip_dummy_atoms(frag) for frag in frags_a]
            clean_frags_b = [strip_dummy_atoms(frag) for frag in frags_b]
            clean_frags_a = [frag for frag in clean_frags_a if frag is not None]
            clean_frags_b = [frag for frag in clean_frags_b if frag is not None]

            if not clean_frags_a or not clean_frags_b:
                return None, "BRICS_clean_failed"

            frag_a = sorted(clean_frags_a, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]
            frag_b = sorted(clean_frags_b, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]

            merged = link_fragments_with_single_bond(frag_a, frag_b)
            if merged is None:
                return None, "Linker_invalid"

            if Descriptors.NumRotatableBonds(merged) > MAX_ROTATABLE_BONDS:
                return None, "Linker_too_flexible"

            return merged, "Fragment_Linker"
    except Exception:
        return None, "DesignEngineError"

    return None, "UnsupportedStrategy"


def pair_id_of(target_a, target_b):
    return f"{target_a}__{target_b}"


def make_candidate_entry(item_a, item_b, mol_des, method, parent_pair_similarity, pair_label):
    can_smi = safe_smiles(mol_des)
    mol_des = Chem.MolFromSmiles(can_smi)
    if mol_des is None:
        return None

    props = calculate_props(mol_des)
    is_valid, reason = validate_designed_mol(mol_des, props=props)
    status = "Pass" if is_valid else "Fail"

    des_fp = build_fp(mol_des)
    sim_a = DataStructs.TanimotoSimilarity(des_fp, item_a["FP"])
    sim_b = DataStructs.TanimotoSimilarity(des_fp, item_b["FP"])

    return {
        "Pair_ID": pair_label,
        "Target_A": item_a["Target_ID"],
        "Target_B": item_b["Target_ID"],
        "Parent_A_Idx": item_a["Idx"],
        "Parent_B_Idx": item_b["Idx"],
        "Parent_A_SMILES": item_a["SMILES"],
        "Parent_B_SMILES": item_b["SMILES"],
        "Parent_Pair_Similarity": round(parent_pair_similarity, 4),
        "Design_SMILES": can_smi,
        "Method": method,
        "Filter_Status": status,
        "Filter_Reason": reason,
        "Sim_A": round(sim_a, 4),
        "Sim_B": round(sim_b, 4),
        "Mean_Similarity": round((sim_a + sim_b) / 2.0, 4),
        "Balance_Similarity": round(min(sim_a, sim_b), 4),
        "Murcko_Scaffold": get_murcko_scaffold_smiles(mol_des),
        "SA_Score": props.get("SA_Score", ""),
        "MW": props.get("MW", ""),
        "LogP": props.get("LogP", ""),
        "QED": props.get("QED", ""),
        "HBD": props.get("HBD", ""),
        "HBA": props.get("HBA", ""),
        "TPSA": props.get("TPSA", ""),
        "Lipinski_Violations": props.get("Lipinski_Violations", ""),
        "RotBonds": props.get("RotBonds", ""),
        "HeavyAtoms": props.get("HeavyAtoms", ""),
    }


def process_chunk(args_pack):
    subset_a_data, list_b_data, threshold, meta = args_pack
    target_a, target_b = meta
    pair_label = pair_id_of(target_a, target_b)
    local_results = []
    fps_b = [item["FP"] for item in list_b_data]

    for item_a in subset_a_data:
        fp_a = item_a["FP"]
        mol_a = item_a["Mol"]
        sims = DataStructs.BulkTanimotoSimilarity(fp_a, fps_b)

        for j, parent_sim in enumerate(sims):
            if parent_sim < threshold:
                continue

            item_b = list_b_data[j]
            mol_b = item_b["Mol"]

            strategies = [("MCS", "Scaffold_Merge")]
            if parent_sim < 0.85:
                strategies.append(("Linker", "Fragment_Linker"))

            for strategy_code, _ in strategies:
                mol_des, note = design_engine(mol_a, mol_b, strategy=strategy_code)
                if mol_des is None:
                    continue

                entry = make_candidate_entry(
                    item_a=item_a,
                    item_b=item_b,
                    mol_des=mol_des,
                    method=note,
                    parent_pair_similarity=parent_sim,
                    pair_label=pair_label,
                )
                if entry is not None:
                    local_results.append(entry)

    return local_results


def find_first_existing(columns, aliases):
    for col in aliases:
        if col in columns:
            return col
    return None


def load_input_table(path):
    return pd.read_csv(path, sep=None, engine="python")


def detect_smiles_column(df):
    smiles_col = find_first_existing(df.columns, SMILES_COLUMN_ALIASES)
    if smiles_col is not None:
        return smiles_col
    for col in df.columns:
        if "smile" in str(col).lower():
            return col
    return None


def infer_target_label(df, fallback_label):
    target_col = find_first_existing(df.columns, TARGET_COLUMN_ALIASES)
    if target_col is None:
        return fallback_label

    values = []
    for value in df[target_col].dropna().tolist():
        text = str(value).strip()
        if text:
            values.append(text)

    if not values:
        return fallback_label

    unique_values = sorted(set(values))
    if len(unique_values) == 1:
        return unique_values[0]
    return fallback_label


def prepare_items_from_df(df, target_label, source_tag):
    smiles_col = detect_smiles_column(df)
    if smiles_col is None:
        raise ValueError(
            "输入文件缺少可识别的 SMILES 列。"
            f" 支持列名: {SMILES_COLUMN_ALIASES} 或任意包含 'smile' 的列名。"
        )

    items = []
    dropped_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Preprocessing {source_tag}"):
        smi = row[smiles_col]
        mol, can_smi = standardize_mol_worker(smi)
        if mol is None:
            dropped_count += 1
            continue

        items.append(
            {
                "Idx": idx,
                "Target_ID": target_label,
                "SMILES": can_smi,
                "Mol": mol,
                "FP": build_fp(mol),
                "N_Atoms": mol.GetNumHeavyAtoms(),
            }
        )

    items.sort(key=lambda x: x["N_Atoms"])
    return items, len(items), dropped_count, smiles_col


def prepare_dual_input_pool(input_files):
    file_a, file_b = input_files
    df_a = load_input_table(file_a)
    df_b = load_input_table(file_b)

    fallback_a = f"{Path(file_a).stem}_A"
    fallback_b = f"{Path(file_b).stem}_B"
    target_a = infer_target_label(df_a, fallback_a)
    target_b = infer_target_label(df_b, fallback_b)

    if target_a == target_b:
        target_a = f"{target_a}_A"
        target_b = f"{target_b}_B"

    items_a, valid_a, drop_a, smiles_col_a = prepare_items_from_df(df_a, target_a, "FileA")
    items_b, valid_b, drop_b, smiles_col_b = prepare_items_from_df(df_b, target_b, "FileB")

    data_pool = {
        target_a: items_a,
        target_b: items_b,
    }
    stats = {
        "target_a": target_a,
        "target_b": target_b,
        "valid_a": valid_a,
        "valid_b": valid_b,
        "drop_a": drop_a,
        "drop_b": drop_b,
        "smiles_col_a": smiles_col_a,
        "smiles_col_b": smiles_col_b,
        "file_a": file_a,
        "file_b": file_b,
    }
    return data_pool, stats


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


def dominates(row_i, row_j):
    better_or_equal = (
        row_i["Sim_A"] >= row_j["Sim_A"]
        and row_i["Sim_B"] >= row_j["Sim_B"]
        and row_i["SA_Score"] <= row_j["SA_Score"]
        and row_i["QED"] >= row_j["QED"]
    )
    strictly_better = (
        row_i["Sim_A"] > row_j["Sim_A"]
        or row_i["Sim_B"] > row_j["Sim_B"]
        or row_i["SA_Score"] < row_j["SA_Score"]
        or row_i["QED"] > row_j["QED"]
    )
    return better_or_equal and strictly_better


def assign_pareto_fronts(df):
    if df.empty:
        return df

    records = df[["Sim_A", "Sim_B", "SA_Score", "QED"]].to_dict("records")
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
    return df.sort_values(
        by=[
            "Pareto_Front",
            "Balance_Similarity",
            "Mean_Similarity",
            "SA_Score",
            "QED",
            "Parent_Pair_Similarity",
        ],
        ascending=[True, False, False, True, False, False],
    ).reset_index(drop=True)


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


def pick_cluster_representatives(df, reps_per_cluster, handoff_size):
    if df.empty:
        return df

    cluster_groups = {}
    cluster_order = []

    for cluster_id, cluster_df in df.groupby("Cluster_ID", sort=False):
        ordered = cluster_df.sort_values(
            by=[
                "Pareto_Front",
                "Balance_Similarity",
                "Mean_Similarity",
                "SA_Score",
                "QED",
            ],
            ascending=[True, False, False, True, False],
        ).reset_index(drop=True)
        cluster_groups[cluster_id] = ordered
        cluster_order.append(
            (
                ordered.iloc[0]["Pareto_Front"],
                -ordered.iloc[0]["Balance_Similarity"],
                -ordered.iloc[0]["Mean_Similarity"],
                ordered.iloc[0]["SA_Score"],
                -ordered.iloc[0]["QED"],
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


def analyze_pair_results(pair_df, args):
    if pair_df.empty:
        return pair_df, pair_df, pair_df, {
            "Pair_ID": "",
            "Generated_Total": 0,
            "Unique_After_Dedup": 0,
            "HardFilter_Pass": 0,
            "Pareto_Pool_Size": 0,
            "Clusters": 0,
            "Handoff_Selected": 0,
        }

    pair_id = pair_df["Pair_ID"].iloc[0]
    dedup_df = deduplicate_pair_results(pair_df)
    dedup_df["_status_rank"] = dedup_df["Filter_Status"].map({"Pass": 0, "Fail": 1}).fillna(2)
    dedup_df = dedup_df.sort_values(
        by=[
            "_status_rank",
            "Balance_Similarity",
            "Mean_Similarity",
            "SA_Score",
            "QED",
        ],
        ascending=[True, False, False, True, False],
    ).drop(columns=["_status_rank"]).reset_index(drop=True)

    pass_df = dedup_df[dedup_df["Filter_Status"] == "Pass"].copy().reset_index(drop=True)
    if pass_df.empty:
        summary = {
            "Pair_ID": pair_id,
            "Generated_Total": len(pair_df),
            "Unique_After_Dedup": len(dedup_df),
            "HardFilter_Pass": 0,
            "Pareto_Pool_Size": 0,
            "Clusters": 0,
            "Handoff_Selected": 0,
        }
        return dedup_df, pass_df, pass_df, summary

    pareto_df = assign_pareto_fronts(pass_df)
    pareto_df = sort_for_pareto_priority(pareto_df)
    pareto_df["Pareto_Rank_Order"] = range(1, len(pareto_df) + 1)

    top_n = min(args.pareto_top_n, len(pareto_df))
    pareto_pool_df = pareto_df.head(top_n).copy().reset_index(drop=True)
    clustered_df = cluster_by_butina(pareto_pool_df, similarity_threshold=args.cluster_similarity)
    clustered_df = sort_for_pareto_priority(clustered_df)
    clustered_df["Cluster_Rank_Order"] = range(1, len(clustered_df) + 1)

    handoff_df = pick_cluster_representatives(
        clustered_df,
        reps_per_cluster=args.reps_per_cluster,
        handoff_size=args.handoff_size,
    )

    summary = {
        "Pair_ID": pair_id,
        "Generated_Total": len(pair_df),
        "Unique_After_Dedup": len(dedup_df),
        "HardFilter_Pass": len(pass_df),
        "Pareto_Pool_Size": len(clustered_df),
        "Clusters": clustered_df["Cluster_ID"].nunique(),
        "Handoff_Selected": len(handoff_df),
    }
    return dedup_df, clustered_df, handoff_df, summary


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
    """Create a slim delivery table for downstream scoring/docking."""
    if df.empty:
        out = pd.DataFrame(columns=DELIVERY_WIDE_COLUMNS)
        return out

    wide = df.copy()
    if "Design_SMILES" in wide.columns:
        wide = wide.rename(columns={"Design_SMILES": "SMILES"})

    selected = []
    for col in DELIVERY_WIDE_COLUMNS:
        if col == "Design_SMILES":
            selected.append("SMILES" if "SMILES" in wide.columns else col)
        elif col in wide.columns:
            selected.append(col)

    wide = wide[[col for col in selected if col in wide.columns]].copy()
    if "SMILES" in wide.columns and "Design_SMILES" not in wide.columns:
        wide = wide.rename(columns={"SMILES": "Design_SMILES"})

    return wide


def get_args():
    parser = argparse.ArgumentParser(
        description="Multi-Target Design v7 - Hard Filter + Pareto + Clustering"
    )
    parser.add_argument(
        "--input-files",
        nargs=2,
        required=True,
        metavar=("FILE_A", "FILE_B"),
        help="输入两个文件，分别对应两个靶点数据源（v4 风格）",
    )
    parser.add_argument("--out-file", type=str, default="Results/Result_v7_handoff.csv")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="母体分子对的 Tanimoto 阈值，推荐 0.4-0.7",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--pareto-top-n", type=int, default=PARETO_TOP_N)
    parser.add_argument(
        "--cluster-similarity",
        type=float,
        default=CLUSTER_SIMILARITY_THRESHOLD,
        help="Butina 聚类相似度阈值（内部 distance cutoff = 1 - similarity），推荐 0.3-0.4",
    )
    parser.add_argument("--reps-per-cluster", type=int, default=REPRESENTATIVES_PER_CLUSTER)
    parser.add_argument("--handoff-size", type=int, default=HANDOFF_SIZE)
    return parser.parse_args()


def main():
    args = get_args()
    max_cores = cpu_count()
    n_workers = args.workers if args.workers > 0 else max(1, max_cores - 2)
    output_paths = build_output_paths(args.out_file)
    file_a, file_b = args.input_files

    print(f"[*] Multi-Target Design v7 | Workers: {n_workers}")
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

    data_pool, input_stats = prepare_dual_input_pool(args.input_files)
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

    target_pairs = [(target_a, target_b)]
    print("[*] Target count: 2 | Pair count: 1")

    all_candidate_frames = []
    pareto_pool_frames = []
    handoff_frames = []
    pair_summaries = []

    for target_a, target_b in target_pairs:
        list_a = data_pool[target_a]
        list_b = data_pool[target_b]
        pair_label = pair_id_of(target_a, target_b)

        print(f"\n>>> Pair: {pair_label} | nA={len(list_a)} vs nB={len(list_b)}")

        chunks_a = [list_a[i:i + args.chunk_size] for i in range(0, len(list_a), args.chunk_size)]
        tasks = [(chunk, list_b, args.threshold, (target_a, target_b)) for chunk in chunks_a]

        pair_results = []
        with Pool(processes=n_workers) as pool:
            for batch_results in tqdm(
                pool.imap_unordered(process_chunk, tasks),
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

        dedup_df, clustered_df, handoff_df, summary = analyze_pair_results(pair_df, args)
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

    wide_delivery_df = build_delivery_wide_table(handoff_df)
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
