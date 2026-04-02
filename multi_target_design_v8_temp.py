# -*- coding: utf-8 -*-
"""
Multi-Target Design v8 - MASH专属工作流
新增：ADMET硬性红线(DILI/BBB/AMES/hERG) + PLAPT亲和力预测 + 4维帕累托(score_1,score_2,HIA,SA)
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
from tqdm import tqdm
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, BRICS, Descriptors, Lipinski, rdFMCS, rdMolDescriptors
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

try:
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
except Exception:
    FilterCatalog = None
    FilterCatalogParams = None

rdBase.DisableLog("rdApp.error")
rdBase.DisableLog("rdApp.warning")
rdBase.DisableLog("rdApp.info")
warnings.filterwarnings("ignore")

# ==========================================
# [配置]
# ==========================================
MAX_INPUT_MOL_WEIGHT = 850
MAX_INPUT_ATOMS = 60
MCS_TIMEOUT = 1
MIN_MCS_ATOMS = 6

MIN_MOL_WEIGHT = 250
MAX_MOL_WEIGHT = 800
MIN_HEAVY_ATOMS = 15
MIN_ROTATABLE_BONDS = 2
MAX_ROTATABLE_BONDS = 10
SA_SCORE_CUTOFF = 4.0
QED_CUTOFF = 0.50

PARETO_TOP_N = 500
CLUSTER_SIMILARITY_THRESHOLD = 0.60   # v8: 0.6
REPRESENTATIVES_PER_CLUSTER = 2
HANDOFF_SIZE = 100
TARGET_LOGP = 3.0                      # v8: 每簇选LogP最接近3.0的代表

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

TARGET_COLUMN_ALIASES = ["target_uniprot_id", "Query_ID", "query_id", "uniprot_id"]
SMILES_COLUMN_ALIASES = ["molecular_smiles", "Hit_SMILES", "hit_smiles", "smiles"]

remover = SaltRemover()
_fscores = None
_pains_catalog = None
_fallback_alert_patterns = None

# ==========================================
# [SA Score] 与v7相同
# ==========================================
def _load_sa_model():
    try:
        from rdkit.Chem import RDConfig
        import gzip, pickle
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
        return round(min(10.0, max(1.0, sa)), 2)
    except Exception:
        ct = Descriptors.BertzCT(mol)
        return round(min(10.0, max(1.0, 1.0 + ct / 300.0)), 2)

# ==========================================
# [PAINS] 与v7相同
# ==========================================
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

# ==========================================
# [v8新增] ADMET评估 - 提取自System/Code/admet/test.py
# 返回 (pass:bool, reason:str, admet_props:dict)
# ==========================================
_admet_model = None

def get_admet_model():
    global _admet_model
    if _admet_model is None:
        try:
            import torch, numpy, argparse as _ap
            torch.serialization.add_safe_globals([
                _ap.Namespace,
                numpy.core.multiarray._reconstruct,
                numpy.ndarray,
                numpy.dtype,
            ])
            from admet_ai import ADMETModel
            _admet_model = ADMETModel()
            print("[ADMET] admet-ai 模型加载成功")
        except ImportError:
            print("[ADMET] 警告: admet-ai 未安装，ADMET硬性红线将跳过")
            _admet_model = False
    return _admet_model

def evaluate_admet(smiles):
    """
    调用 admet-ai 评估。
    硬性红线（MASH专属）：AMES / hERG / DILI / BBB_Penetration
    返回 (pass_filter:bool, fail_reason:str, props:dict)
    props 包含 HIA, QED, hERG, AMES, Fsp3 供后续帕累托使用
    """
    model = get_admet_model()
    if not model:
        # admet-ai不可用，跳过ADMET过滤，返回空props
        return True, "Pass", {}

    try:
        p = model.predict(smiles=smiles)
    except Exception as e:
        return True, "Pass", {}  # 预测失败不淘汰，保守处理

    reasons = []
    # 硬性红线（一票否决）
    if p.get('AMES', 0) > 0.5:
        reasons.append("AMES_Toxic")
    if p.get('hERG', 0) > 0.5:
        reasons.append("hERG_Risk")
    # MASH核心护城河
    if p.get('DILI', 0) > 0.5:
        reasons.append("DILI_Risk")
    if p.get('BBB_Martini', p.get('BBB_Penetration', 0)) > 0.5:
        reasons.append("BBB_Penetration")

    props = {
        "HIA":  round(float(p.get('HIA_Hou', 0)), 4),
        "QED":  round(float(p.get('QED', 0)), 4),
        "hERG": round(float(p.get('hERG', 0)), 4),
        "AMES": round(float(p.get('AMES', 0)), 4),
        "DILI": round(float(p.get('DILI', 0)), 4),
        "Fsp3": round(float(p.get('Fsp3', 0)), 4),
    }

    if reasons:
        return False, ",".join(reasons), props
    return True, "Pass", props

# ==========================================
# [v8新增] PLAPT亲和力预测
# 提取自 System/Code/pre.py :: screen_affinity()
# ==========================================
_plapt_instance = None

def get_plapt():
    global _plapt_instance
    if _plapt_instance is None:
        try:
            from plapt.plapt import Plapt
            with redirect_stdout(io.StringIO()):
                _plapt_instance = Plapt()
            print("[PLAPT] 亲和力模型加载成功")
        except ImportError:
            print("[PLAPT] 警告: plapt 未安装，亲和力预测将跳过（score_1/score_2=0）")
            _plapt_instance = False
    return _plapt_instance

def predict_affinity_batch(smiles_list, target_seq):
    """对一批SMILES预测对单个靶点的pKd，返回与smiles_list等长的float列表"""
    plapt = get_plapt()
    if not plapt:
        return [0.0] * len(smiles_list)
    try:
        sequences = [target_seq] * len(smiles_list)
        results = plapt.predict_affinity(sequences, smiles_list)
        out = []
        for r in results:
            val = r.get('affinity', list(r.values())[0]) if isinstance(r, dict) else r
            out.append(round(float(val), 4))
        return out
    except Exception as e:
        print(f"[PLAPT] 预测失败: {e}")
        return [0.0] * len(smiles_list)

def get_target_sequence(uniprot_id, local_fasta_path=None):
    """本地FASTA优先，fallback联网UniProt。提取自 pre.py :: get_target_sequences()"""
    sequence = ""
    if local_fasta_path and os.path.exists(local_fasta_path):
        with open(local_fasta_path, 'r') as f:
            found = False
            for line in f:
                if line.startswith('>'):
                    if f"|{uniprot_id}|" in line or line.split()[0].endswith(uniprot_id):
                        found = True
                        continue
                    elif found:
                        break
                if found:
                    sequence += line.strip()
    if not sequence:
        try:
            url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
            resp = requests.get(url, timeout=15)
            if resp.ok:
                sequence = "".join(resp.text.splitlines()[1:])
        except Exception as e:
            print(f"[UniProt] 联网获取 {uniprot_id} 失败: {e}")
    return sequence

# ==========================================
# [分子工具] 与v7相同
# ==========================================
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
        return Chem.MolFromSmiles(can_smi), can_smi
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
        return AllChem.EmbedMolecule(mol_h, params) == 0
    except Exception:
        return False

def validate_designed_mol(mol, props=None):
    """硬性门槛过滤（不含ADMET，ADMET在后续单独调用）"""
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

# ==========================================
# [设计引擎] 与v7相同
# ==========================================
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
        frag_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=list(match), isomericSmiles=True, canonical=True)
        frag = Chem.MolFromSmiles(frag_smi)
        if frag is None:
            return None
        Chem.SanitizeMol(frag)
        return frag
    except Exception:
        return None

def pick_attachment_atom(mol):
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
            clean_frags_a = [f for f in (strip_dummy_atoms(x) for x in frags_a) if f is not None]
            clean_frags_b = [f for f in (strip_dummy_atoms(x) for x in frags_b) if f is not None]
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

# ==========================================
# [候选分子构建] 与v7相同（不含ADMET，ADMET后置批量处理）
# ==========================================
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
                    item_a=item_a, item_b=item_b, mol_des=mol_des,
                    method=note, parent_pair_similarity=parent_sim, pair_label=pair_label,
                )
                if entry is not None:
                    local_results.append(entry)

    return local_results

# ==========================================
# [v8新增] ADMET批量过滤 + PLAPT批量预测
# 在多进程设计完成后，对Pass分子统一处理
# ==========================================
def run_admet_filter(pass_df):
    """
    对硬过滤通过的分子批量运行ADMET红线检查。
    返回新的DataFrame，增加 HIA/hERG/AMES/DILI/Fsp3 列，
    并将ADMET不通过的分子标记为Fail。
    """
    print(">>> [Step ADMET] MASH专属毒理红线过滤...")
    smiles_list = pass_df["Design_SMILES"].tolist()

    hia_vals, herg_vals, ames_vals, dili_vals, fsp3_vals = [], [], [], [], []
    admet_reasons = []

    for smi in tqdm(smiles_list, desc="ADMET评估"):
        ok, reason, props = evaluate_admet(smi)
        hia_vals.append(props.get("HIA", 0.0))
        herg_vals.append(props.get("hERG", 0.0))
        ames_vals.append(props.get("AMES", 0.0))
        dili_vals.append(props.get("DILI", 0.0))
        fsp3_vals.append(props.get("Fsp3", 0.0))
        admet_reasons.append("" if ok else reason)

    out = pass_df.copy()
    out["HIA"] = hia_vals
    out["hERG_prob"] = herg_vals
    out["AMES_prob"] = ames_vals
    out["DILI_prob"] = dili_vals
    out["Fsp3"] = fsp3_vals

    # 将ADMET不通过的分
