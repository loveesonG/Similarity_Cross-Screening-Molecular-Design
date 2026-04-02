import argparse
import pandas as pd
import sys
import numpy as np
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdFMCS, BRICS, Lipinski
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit import DataStructs
from rdkit import rdBase

# ==========================================
# [配置] RDKit 日志静音
# ==========================================
rdBase.DisableLog('rdApp.error')
rdBase.DisableLog('rdApp.warning')
rdBase.DisableLog('rdApp.info')

# ==========================================
# [配置] 结构警报库 (SMARTS) - 负面清单
# ==========================================
STRUCTURAL_ALERTS = {
    "PAINS_Quinone": "[#6](=[#8])[#6][#6](=[#8])",
    "PAINS_Catechol": "[O;H1]-c1c([O;H1])cccc1",
    "Acyl_halide": "C(=O)[Cl,Br,I]",
    "Peroxide": "OO",
    "Isocyanate": "N=C=O",
    "Nitro_group": "[N+](=O)[O-]",
    "Michael_Acceptor": "C=CC(=O)[!O;!N]",
    "Aldehyde": "[CX3H1](=O)[#6]", 
    "Beta_Lactam": "C1C(=O)NC1"
}

# ==========================================
# 1. 核心函数
# ==========================================

def get_args():
    parser = argparse.ArgumentParser(
        description="多靶点药物设计流程 v4",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--input-files', nargs=2, required=True, metavar=('FILE_A', 'FILE_B'), help='输入两个TSV文件')
    parser.add_argument('--out-file', type=str, default='Final_Candidates.csv', help='输出CSV路径')
    parser.add_argument('--threshold', type=float, default=0.4, help='相似性筛选阈值 (默认: 0.4)')
    return parser.parse_args()

remover = SaltRemover()

def standardize_mol(smi):
    if pd.isna(smi): return None, None
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            mol = remover.StripMol(mol)
            can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            return mol, can_smi
    except:
        pass
    return None, None

def check_structural_alerts(mol):
    """检查 PAINS 和 毒性警报"""
    violations = []
    for name, smarts in STRUCTURAL_ALERTS.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern and mol.HasSubstructMatch(pattern):
            violations.append(name)
    if violations:
        return False, "; ".join(violations)
    return True, "Pass"

def calculate_comprehensive_props(mol):
    """
    计算全套性质：理化 + QED + Lipinski + SA
    """
    if not mol: return {}
    
    # 1. 基础理化
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    tpsa = Descriptors.TPSA(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    
    # 2. QED (药物相似性，0-1，越高越好)
    qed = Descriptors.qed(mol)
    
    # 3. Lipinski 违规计数
    lip_violation = 0
    if mw > 500: lip_violation += 1
    if logp > 5: lip_violation += 1
    if hbd > 5: lip_violation += 1
    if hba > 10: lip_violation += 1
    
    # 4. SA Score Proxy (合成难度，越低越好)
    bertz = Descriptors.BertzCT(mol)
    stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    rings = Lipinski.RingCount(mol)
    # 简易公式
    sa_proxy = np.log1p(bertz) + (0.5 * stereo) + (0.2 * rings)
    if mw > 600: sa_proxy += 1.0

    return {
        'MW': round(mw, 2),
        'LogP': round(logp, 2),
        'QED': round(qed, 3),  
        'Lipinski_Violations': lip_violation,
        'HBD': hbd,
        'HBA': hba,
        'TPSA': round(tpsa, 2),
        'RotBonds': rot_bonds,
        'SA_Proxy': round(sa_proxy, 2)
    }

def design_engine(mol_a, mol_b, strategy='MCS'):
    try:
        if strategy == 'MCS':
            mcs = rdFMCS.FindMCS([mol_a, mol_b], ringMatchesRingOnly=True, completeRingsOnly=True, timeout=2)
            if mcs.numAtoms < 6: return None, "Fail: MCS too small"
            core = Chem.MolFromSmarts(mcs.smartsString)
            if core: 
                Chem.SanitizeMol(core)
                return core, "Success: Scaffold Merging"
            
        elif strategy == 'Linker':
            frags_a = list(BRICS.BRICSDecompose(mol_a, returnMols=True))
            frags_b = list(BRICS.BRICSDecompose(mol_b, returnMols=True))
            if not frags_a or not frags_b: return None, "Fail: Fragmentation failed"
            
            f_a = sorted(frags_a, key=lambda x: x.GetNumAtoms(), reverse=True)[0]
            f_b = sorted(frags_b, key=lambda x: x.GetNumAtoms(), reverse=True)[0]
            
            # 使用乙基连接
            combo_smi = f"{Chem.MolToSmiles(f_a).replace('*','')}CC{Chem.MolToSmiles(f_b).replace('*','')}"
            combo_mol = Chem.MolFromSmiles(combo_smi)
            if combo_mol:
                Chem.SanitizeMol(combo_mol)
                return combo_mol, "Success: Linker (C2-Chain)"
    except:
        return None, "Error"
    return None, "Fail"

def load_data_with_progress(filepath, tag):
    print(f"[*] Reading {tag}: {filepath}")
    try: df = pd.read_csv(filepath, sep='\t')
    except: sys.exit(1)
        
    cols = [c for c in df.columns if 'smile' in c.lower()]
    if not cols: sys.exit(1)
    smi_col = cols[0]
    
    valid_data = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"   Cleaning {tag}", unit="mol"):
        mol, can_smi = standardize_mol(row[smi_col])
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            valid_data.append({'ID': f"{tag}_{idx}", 'SMILES': can_smi, 'Mol': mol, 'FP': fp})
    return pd.DataFrame(valid_data)

# ==========================================
# 2. 主流程
# ==========================================
def main():
    args = get_args()
    print("="*60)
    print("      Multi-Target Design v4")
    print("="*60)

    # 1. 加载
    df_a = load_data_with_progress(args.input_files[0], "TargetA")
    df_b = load_data_with_progress(args.input_files[1], "TargetB")
    if df_a.empty or df_b.empty: sys.exit("No valid data.")

    # 2. 筛选与设计
    print(f"[*] Screening & Designing (Threshold >= {args.threshold})...")
    results = []
    fps_b = list(df_b['FP'])
    stats = {'hits': 0, 'designed': 0, 'passed_filter': 0}

    for i in tqdm(range(len(df_a)), desc="   Processing", unit="row"):
        fp_a = df_a.iloc[i]['FP']
        row_a = df_a.iloc[i]
        sims = DataStructs.BulkTanimotoSimilarity(fp_a, fps_b)
        
        for j, sim in enumerate(sims):
            if sim >= args.threshold:
                stats['hits'] += 1
                row_b = df_b.iloc[j]
                
                strategies = [('MCS', 'Scaffold_Merge')]
                if sim < 0.85: strategies.append(('Linker', 'Fragment_Linker'))
                
                for strat_code, strat_name in strategies:
                    mol_des, note = design_engine(row_a['Mol'], row_b['Mol'], strat_code)
                    
                    if mol_des:
                        # 1. 结构警报
                        is_safe, alert_msg = check_structural_alerts(mol_des)
                        # 2. 全套性质 (含 QED, Lipinski)
                        props = calculate_comprehensive_props(mol_des)
                        
                        # 3. 综合过滤器
                        filter_status = "Pass"
                        if not is_safe:
                            filter_status = f"Fail: {alert_msg}"
                        elif props['MW'] > 800:
                            filter_status = "Fail: MW>800"
                        elif props['Lipinski_Violations'] > 2: # 允许违反最多2条
                            filter_status = "Fail: Lipinski>2"
                        elif props['RotBonds'] > 15:
                            filter_status = "Fail: Too Flexible"
                        
                        if filter_status == "Pass":
                            stats['passed_filter'] += 1

                        entry = {
                            'Parent_A': row_a['ID'],
                            'Parent_B': row_b['ID'],
                            'Similarity': round(sim, 4),
                            'Design_SMILES': Chem.MolToSmiles(mol_des),
                            'Method': strat_name,
                            'Filter_Status': filter_status,
                            'Alerts': alert_msg if not is_safe else "None"
                        }
                        entry.update(props)
                        results.append(entry)
                        stats['designed'] += 1

    # 3. 导出与智能排序
    print("-" * 60)
    if results:
        res_df = pd.DataFrame(results)
        
        # 排序逻辑: 
        # 1. 先把 "Pass" 的排在前面 (Status_Rank = 0)
        # 2. 在 Pass 里，把 QED 高的排在前面 (降序)
        # 3. 如果 QED 一样，把合成难度 SA 低的排在前面 (升序)
        
        res_df['Status_Rank'] = res_df['Filter_Status'].apply(lambda x: 0 if x == 'Pass' else 1)
        res_df = res_df.sort_values(by=['Status_Rank', 'QED', 'SA_Proxy'], ascending=[True, False, True])
        del res_df['Status_Rank'] # 删掉辅助列
        
        res_df.to_csv(args.out_file, index=False)
        print(f"[SUCCESS] Saved to: {args.out_file}")
        
        passed = res_df[res_df['Filter_Status'] == 'Pass']
        print(f"[*] Stats: Designed {len(res_df)} | Passed {len(passed)}")
        
        if not passed.empty:
            print("\n[Top Recommendation] Best molecule based on QED & SA:")
            best = passed.iloc[0]
            print(f"   SMILES: {best['Design_SMILES']}")
            print(f"   QED: {best['QED']} | SA: {best['SA_Proxy']} | MW: {best['MW']}")
    else:
        print("[WARNING] No molecules generated.")

if __name__ == "__main__":
    main()