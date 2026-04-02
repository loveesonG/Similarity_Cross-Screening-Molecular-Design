# -*- coding: utf-8 -*-
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdFMCS, BRICS, Lipinski
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit import DataStructs
from rdkit import rdBase
from rdkit.Chem import RWMol
from itertools import combinations
from multiprocessing import Pool, cpu_count

# ==========================================
# [配置] RDKit 日志静音
# ==========================================
rdBase.DisableLog('rdApp.error')
rdBase.DisableLog('rdApp.warning')
rdBase.DisableLog('rdApp.info')

# ==========================================
# [关键配置] 熔断阈值
# ==========================================
MAX_MOL_WEIGHT = 850
MAX_ATOMS = 60
MCS_TIMEOUT = 1

# ==========================================
# [新增] 分子对接适用性过滤阈值
# 解决下游反馈：分子太小/太大/无效
# ==========================================
MIN_MOL_WEIGHT = 250        # 分子量下限，过滤过小分子
MIN_HEAVY_ATOMS = 15        # 重原子数下限
MIN_ROTATABLE_BONDS = 2     # 可旋转键下限（太少则分子太刚性，对接无意义）
MAX_ROTATABLE_BONDS = 10    # 可旋转键上限（太多则构象空间过大，对接不收敛）

# ==========================================
# [新增] SA Score 合成可行性阈值（第一考量指标）
# SA Score: 1(易合成) ~ 10(难合成)，<=3为优，<=4为可接受
# ==========================================
SA_SCORE_CUTOFF = 4.0       # SA Score > 4.0 直接过滤

STRUCTURAL_ALERTS = {
    "PAINS_Quinone": "[#6](=[#8])[#6][#6](=[#8])",
    "Acyl_halide": "C(=O)[Cl,Br,I]",
    "Peroxide": "OO",
    "Isocyanate": "N=C=O",
    "Nitro_group": "[N+](=O)[O-]",
    "Michael_Acceptor": "C=CC(=O)[!O;!N]",
    "Aldehyde": "[CX3H1](=O)[#6]"
}

remover = SaltRemover()

# ==========================================
# SA Score 计算（基于RDKit内置实现）
# ==========================================
def _load_sa_model():
    """加载SA Score所需的片段频率数据"""
    try:
        from rdkit.Chem import RDConfig
        import os, pickle, gzip
        sa_path = os.path.join(RDConfig.RDContribDir, 'SA_Score', 'fpscores.pkl.gz')
        with gzip.open(sa_path) as f:
            data = pickle.load(f)
        outDict = {}
        for i in data:
            for j in range(1, len(i)):
                outDict[i[j]] = float(i[0])
        return outDict
    except Exception:
        return None

_fscores = _load_sa_model()

def calculate_sa_score(mol):
    """
    计算SA Score (1=易合成, 10=难合成)
    若无法加载模型则回退到BertzCT代理
    """
    if _fscores is None:
        # 回退：BertzCT归一化到1-10区间
        ct = Descriptors.BertzCT(mol)
        return min(10.0, max(1.0, 1.0 + ct / 300.0))

    try:
        import math
        # 片段贡献
        fp = AllChem.GetMorganFingerprint(mol, 2)
        fps = fp.GetNonzeroElements()
        score1 = sum(_fscores.get(bit, -4) * count for bit, count in fps.items())
        score1 /= float(mol.GetNumAtoms())

        # 环系惩罚
        ri = mol.GetRingInfo()
        nspiro = Descriptors.rdMolDescriptors.CalcNumSpiroAtoms(mol)
        nbridged = Descriptors.rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        ring_penalty = 0
        for ring in ri.AtomRings():
            if len(ring) > 6:
                ring_penalty += 1
        score2 = 0 - nspiro - nbridged - ring_penalty

        # 手性惩罚
        nstereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        score3 = 0 - math.log10(nstereo + 1)

        # 分子大小惩罚
        natoms = mol.GetNumAtoms()
        score4 = 0 - math.log10(natoms) if natoms > 45 else 0

        sascore = score1 + score2 + score3 + score4
        # 归一化到1-10
        sascore = 11.0 - (sascore + 5.0) / 1.5
        sascore = min(10.0, max(1.0, sascore))
        return round(sascore, 2)
    except Exception:
        ct = Descriptors.BertzCT(mol)
        return min(10.0, max(1.0, 1.0 + ct / 300.0))


def standardize_mol_worker(smi):
    if pd.isna(smi): return None, None
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None: return None, None
        if mol.GetNumHeavyAtoms() > MAX_ATOMS: return None, None
        mol = remover.StripMol(mol)
        if mol is None or mol.GetNumAtoms() == 0: return None, None
        if Descriptors.MolWt(mol) > MAX_MOL_WEIGHT: return None, None
        # 验证分子有效性
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return None, None
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        if not can_smi: return None, None
        return mol, can_smi
    except Exception:
        pass
    return None, None


def check_structural_alerts(mol):
    violations = []
    for name, smarts in STRUCTURAL_ALERTS.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern and mol.HasSubstructMatch(pattern):
            violations.append(name)
    if violations: return False, "; ".join(violations)
    return True, "Pass"


def calculate_props(mol):
    if not mol: return {}
    sa = calculate_sa_score(mol)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    lip_viol = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return {
        'SA_Score': sa,
        'MW': round(mw, 2),
        'LogP': round(logp, 2),
        'QED': round(Descriptors.qed(mol), 3),
        'HBD': hbd,
        'HBA': hba,
        'TPSA': round(Descriptors.TPSA(mol), 2),
        'Lipinski_Violations': lip_viol,
        'RotBonds': Descriptors.NumRotatableBonds(mol),
        'HeavyAtoms': mol.GetNumHeavyAtoms(),
    }


def validate_designed_mol(mol):
    """
    验证设计分子是否适合分子对接。
    返回 (is_valid, reason)
    """
    if mol is None:
        return False, "Fail: None molecule"

    # 严格验证SMILES可解析性
    try:
        smi = Chem.MolToSmiles(mol)
        check = Chem.MolFromSmiles(smi)
        if check is None:
            return False, "Fail: Invalid SMILES"
    except Exception:
        return False, "Fail: SMILES error"

    n_heavy = mol.GetNumHeavyAtoms()
    mw = Descriptors.MolWt(mol)
    rb = Descriptors.NumRotatableBonds(mol)

    if n_heavy < MIN_HEAVY_ATOMS:
        return False, f"Fail: TooSmall(HeavyAtoms={n_heavy}<{MIN_HEAVY_ATOMS})"
    if mw < MIN_MOL_WEIGHT:
        return False, f"Fail: TooSmall(MW={mw:.0f}<{MIN_MOL_WEIGHT})"
    if mw > 800:
        return False, f"Fail: TooBig(MW={mw:.0f}>800)"
    if rb < MIN_ROTATABLE_BONDS:
        return False, f"Fail: TooRigid(RotBonds={rb}<{MIN_ROTATABLE_BONDS})"
    if rb > MAX_ROTATABLE_BONDS:
        return False, f"Fail: TooFlexible(RotBonds={rb}>{MAX_ROTATABLE_BONDS})"

    # 3D构象可行性验证（最后执行，计算成本最高）
    # 剔除"2D合法但3D空间上无法存在"的分子，防止对接软件报错
    try:
        mol_h = Chem.AddHs(mol)
        res = AllChem.EmbedMolecule(mol_h, maxAttempts=10, randomSeed=42)
        if res != 0:
            return False, "Fail: Invalid_3D_Geometry"
    except Exception:
        return False, "Fail: 3D_embed_error"

    return True, "Pass"


def design_engine(mol_a, mol_b, strategy='MCS'):
    """
    分子设计引擎。

    修复：
    - MCS策略：不再直接返回SMARTS core，而是从母体分子中提取对应子结构
    - Linker策略：限制linker长度，避免可旋转键过多
    """
    try:
        if strategy == 'MCS':
            mcs = rdFMCS.FindMCS(
                [mol_a, mol_b],
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=MCS_TIMEOUT
            )
            if mcs.numAtoms < 6:
                return None, "Fail: MCS too small"

            core_query = Chem.MolFromSmarts(mcs.smartsString)
            if core_query is None:
                return None, "Fail: MCS SMARTS invalid"

            # [修复] 从mol_a中提取MCS对应的真实子结构（有效SMILES，非SMARTS）
            match_a = mol_a.GetSubstructMatch(core_query)
            if not match_a:
                return None, "Fail: MCS no match"

            # 提取子结构作为设计分子基础
            em = RWMol(mol_a)
            atoms_to_keep = set(match_a)
            atoms_to_remove = sorted(
                [a.GetIdx() for a in em.GetAtoms() if a.GetIdx() not in atoms_to_keep],
                reverse=True
            )
            for idx in atoms_to_remove:
                em.RemoveAtom(idx)

            try:
                Chem.SanitizeMol(em)
                # 验证生成的分子有效
                smi = Chem.MolToSmiles(em)
                result_mol = Chem.MolFromSmiles(smi)
                if result_mol:
                    return result_mol, "Success: Scaffold_Merge"
            except Exception:
                pass
            return None, "Fail: MCS sanitize error"

        elif strategy == 'Linker':
            frags_a = list(BRICS.BRICSDecompose(mol_a, returnMols=True))
            frags_b = list(BRICS.BRICSDecompose(mol_b, returnMols=True))
            if not frags_a or not frags_b:
                return None, "Fail: Frag"

            # 取最大碎片
            f_a = sorted(frags_a, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]
            f_b = sorted(frags_b, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]

            smi_a = Chem.MolToSmiles(f_a).replace('[*]', '').replace('*', '')
            smi_b = Chem.MolToSmiles(f_b).replace('[*]', '').replace('*', '')

            if not smi_a or not smi_b:
                return None, "Fail: Empty frag SMILES"

            # [修复] 使用单键连接（而非CC），减少可旋转键数量
            # 同时检查连接后的可旋转键是否超限
            combo_smi = f"{smi_a}-{smi_b}"
            combo_mol = Chem.MolFromSmiles(combo_smi)
            if combo_mol is None:
                # 回退：直接拼接
                combo_smi = smi_a + smi_b
                combo_mol = Chem.MolFromSmiles(combo_smi)

            if combo_mol:
                try:
                    Chem.SanitizeMol(combo_mol)
                    # 验证可旋转键不超限
                    rb = Descriptors.NumRotatableBonds(combo_mol)
                    if rb > MAX_ROTATABLE_BONDS:
                        return None, f"Fail: Linker RotBonds={rb}>{MAX_ROTATABLE_BONDS}"
                    return combo_mol, "Success: Fragment_Linker"
                except Exception:
                    pass
            return None, "Fail: Linker invalid"

    except Exception:
        return None, "Error"
    return None, "Fail"


def process_chunk(args_pack):
    subset_a_data, list_b_data, threshold, meta = args_pack
    tid_a, tid_b = meta
    local_results = []

    fps_b = [x['FP'] for x in list_b_data]

    for item_a in subset_a_data:
        fp_a = item_a['FP']
        mol_a = item_a['Mol']

        sims = DataStructs.BulkTanimotoSimilarity(fp_a, fps_b)

        for j, sim in enumerate(sims):
            if sim >= threshold:
                item_b = list_b_data[j]
                mol_b = item_b['Mol']

                strategies = [('MCS', 'Scaffold_Merge')]
                if sim < 0.85:
                    strategies.append(('Linker', 'Fragment_Linker'))

                for strat_code, strat_name in strategies:
                    mol_des, note = design_engine(mol_a, mol_b, strat_code)

                    if mol_des is None:
                        continue

                    # ==========================================
                    # [核心改进] 过滤顺序：
                    # 1. 分子有效性 + 对接适用性（大小/旋转键）
                    # 2. SA Score（合成可行性，第一考量指标）
                    # 3. 结构警报
                    # ==========================================

                    # Step 1: 对接适用性验证
                    is_dockable, dock_reason = validate_designed_mol(mol_des)
                    if not is_dockable:
                        continue  # 直接丢弃，不写入结果

                    props = calculate_props(mol_des)

                    # Step 2: SA Score 作为第一考量指标
                    sa_score = props.get('SA_Score', 10.0)
                    if sa_score > SA_SCORE_CUTOFF:
                        filter_status = f"Fail: SA_Score={sa_score}>{SA_SCORE_CUTOFF}"
                    else:
                        # Step 3: 结构警报
                        is_safe, alert_msg = check_structural_alerts(mol_des)
                        if not is_safe:
                            filter_status = f"Fail: {alert_msg}"
                        else:
                            filter_status = "Pass"

                    entry = {
                        'Target_A': tid_a, 'Target_B': tid_b,
                        'Parent_A_Idx': item_a['Idx'], 'Parent_B_Idx': item_b['Idx'],
                        'Similarity': round(sim, 4),
                        'Design_SMILES': Chem.MolToSmiles(mol_des),
                        'Method': strat_name,
                        'Filter_Status': filter_status,
                        'SA_Score': props.get('SA_Score', ''),
                        'MW': props.get('MW', ''),
                        'LogP': props.get('LogP', ''),
                        'QED': props.get('QED', ''),
                        'HBD': props.get('HBD', ''),
                        'HBA': props.get('HBA', ''),
                        'TPSA': props.get('TPSA', ''),
                        'Lipinski_Violations': props.get('Lipinski_Violations', ''),
                        'RotBonds': props.get('RotBonds', ''),
                        'HeavyAtoms': props.get('HeavyAtoms', ''),
                    }
                    local_results.append(entry)

    return local_results


def get_args():
    parser = argparse.ArgumentParser(description="Multi-Target Design v6 - Docking-Ready")
    parser.add_argument('--input-file', type=str, required=True)
    parser.add_argument('--out-file', type=str, default='Result_v6.csv')
    parser.add_argument('--threshold', type=float, default=0.4) # Tanimoto相似度阈值，默认0.4，推荐值是0.4-0.7之间
    parser.add_argument('--workers', type=int, default=0)
    return parser.parse_args()


def main():
    args = get_args()
    max_cores = cpu_count()
    n_workers = args.workers if args.workers > 0 else max(1, max_cores - 2)

    print(f"[*] Multi-Target Design v6 | Workers: {n_workers}")
    print(f"[*] Input filters: MaxMW={MAX_MOL_WEIGHT}, MaxAtoms={MAX_ATOMS}")
    print(f"[*] Docking filters: MW=[{MIN_MOL_WEIGHT},{800}], HeavyAtoms>={MIN_HEAVY_ATOMS}, RotBonds=[{MIN_ROTATABLE_BONDS},{MAX_ROTATABLE_BONDS}]")
    print(f"[*] SA Score cutoff (1st priority): <= {SA_SCORE_CUTOFF}")

    df = pd.read_csv(args.input_file, sep='\t')
    data_pool = {}

    print("[*] Preprocessing & Filtering...")
    valid_count = 0
    dropped_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        tid = row['target_uniprot_id']
        smi = row['molecular_smiles']

        mol, can_smi = standardize_mol_worker(smi)

        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            n_atoms = mol.GetNumHeavyAtoms()
            item = {'Idx': idx, 'Mol': mol, 'FP': fp, 'N_Atoms': n_atoms}

            if tid not in data_pool:
                data_pool[tid] = []
            data_pool[tid].append(item)
            valid_count += 1
        else:
            dropped_count += 1

    print(f"[*] Valid: {valid_count} | Dropped: {dropped_count}")

    for tid in data_pool:
        data_pool[tid].sort(key=lambda x: x['N_Atoms'])

    unique_targets = sorted(list(data_pool.keys()))

    target_pairs = list(combinations(unique_targets, 2))
    all_results = []

    for (tid_a, tid_b) in target_pairs:
        print(f"\n>>> Pair: {tid_a} (n={len(data_pool[tid_a])}) vs {tid_b} (n={len(data_pool[tid_b])})")

        list_a = data_pool[tid_a]
        list_b = data_pool[tid_b]

        chunk_size = 50
        chunks_a = [list_a[i:i + chunk_size] for i in range(0, len(list_a), chunk_size)]
        tasks = [(chunk, list_b, args.threshold, (tid_a, tid_b)) for chunk in chunks_a]

        total_des = 0
        with Pool(processes=n_workers) as pool:
            for batch_results in tqdm(pool.imap_unordered(process_chunk, tasks), total=len(tasks)):
                if batch_results:
                    all_results.extend(batch_results)
                    total_des += len(batch_results)
        print(f"   Generated (docking-ready): {total_des}")

    if all_results:
        res_df = pd.DataFrame(all_results)
        # 排序：Pass优先，SA_Score升序（越小越易合成），QED降序
        res_df['_rank'] = res_df['Filter_Status'].apply(lambda x: 0 if x == 'Pass' else 1)
        res_df = res_df.sort_values(by=['_rank', 'SA_Score', 'QED'], ascending=[True, True, False])
        res_df.drop(columns=['_rank'], inplace=True)
        res_df.to_csv(args.out_file, index=False)
        passed = len(res_df[res_df['Filter_Status'] == 'Pass'])
        print(f"\n[SUCCESS] 保存至: {args.out_file}")
        print(f"[*] 总分子数: {len(res_df)} | 可直接对接: {passed}")


if __name__ == "__main__":
    main()
