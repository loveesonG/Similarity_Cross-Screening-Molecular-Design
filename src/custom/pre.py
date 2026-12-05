import warnings
import requests
import io
import os
import sys
import pandas as pd
import numpy as np
import torch
import argparse
from contextlib import redirect_stdout
from sklearn.ensemble import RandomForestClassifier

# --- 1. 环境与全局配置 ---
# 允许加载特定非张量类型以支持 ADMET-AI
torch.serialization.add_safe_globals([
    argparse.Namespace, 
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype
])

os.environ['HUGGINGFACE_HUB_CACHE'] = '/root/System/Code/plapt/hf_cache'
warnings.filterwarnings("ignore")

import onnxruntime as ort
from transformers import logging as transformers_logging
from plapt.plapt import Plapt
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, Lipinski, FilterCatalog, RDConfig
from admet_ai import ADMETModel

# 动态加载 SA_Score 模块
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer

ort.set_default_logger_severity(3)
transformers_logging.set_verbosity_error()

# 亲和力预测
def screen_affinity(smiles_list, target_dict):
    print(">>> [Step 1] 亲和力预测...")
    with redirect_stdout(io.StringIO()):
        plapt = Plapt()

    all_results = []
    for name, seq in target_dict.items():
        print(f"    正在计算靶点: {name}")
        current_sequences = [seq] * len(smiles_list)
        affinities = plapt.predict_affinity(current_sequences, smiles_list)
    
        for i, score in enumerate(affinities):
            val = score.get('affinity', list(score.values())[0]) if isinstance(score, dict) else score
            all_results.append({
                "Compound_SMILES": smiles_list[i],
                "Target": name,
                "Affinity_pKd": round(float(val), 4)
            })

    # 构建透视表
    df = pd.DataFrame(all_results)
    comparison_table = df.pivot(index="Compound_SMILES", columns="Target", values="Affinity_pKd")

    # 计算平衡得分 (假设对比前两个靶点)
    cols = list(target_dict.keys())
    if len(cols) >= 2:
        t1, t2 = cols[0], cols[1]
        comparison_table['Abs_Difference'] = (comparison_table[t1] - comparison_table[t2]).abs()
        comparison_table['Balanced_Score'] = (
            (comparison_table[t1] + comparison_table[t2]) / 2 - comparison_table['Abs_Difference']
        )
    
    return comparison_table

# 成药性评估
def evaluate_druggability(smiles_list=None):

    print(">>> [Step 2] 成药性评估...")

    admet_model = ADMETModel()
    
    # 初始化 PAINS 过滤器
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(params)

    results = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if not mol: continue
        
        p = admet_model.predict(smiles=smiles)
        fsp3 = Lipinski.FractionCSP3(mol)
        has_pains = pains_catalog.HasMatch(mol)
        sa_score = sascorer.calculateScore(mol) if sascorer else 5.0
        
        # 打分逻辑
        score = 70
        reasons = []
        if p['AMES'] > 0.5: score -= 40; reasons.append("AMES_Toxic")
        if p['hERG'] > 0.5: score -= 30; reasons.append("hERG_Risk")
        if has_pains: score -= 20; reasons.append("PAINS_Hit")
        if p['QED'] > 0.65: score += 10
        if p['HIA_Hou'] > 0.8: score += 10
        if sa_score > 4.5: score -= 15; reasons.append("High_SA_Score")
        if fsp3 < 0.3: score -= 5; reasons.append("Low_Fsp3")
        
        status = "Green" if score >= 80 and not reasons else ("Red" if score < 60 else "Yellow")
        
        results.append({
            "Compound_SMILES": smiles,
            "Druggability_Score": max(0, min(100, score)),
            "Status": status,
            "QED": round(p['QED'], 3),
            "SAScore": round(sa_score, 2),
            "Fsp3": round(fsp3, 2),
            "HIA": round(p['HIA_Hou'], 3),
            "hERG": round(p['hERG'], 3),
            "AMES": round(p['AMES'], 3),
            "Issues": ", ".join(reasons) if reasons else "None"
        })

    df_report = pd.DataFrame(results).set_index("Compound_SMILES")
    return df_report

#  综合评分
def apply_ai_ranking(merged_df):

    print(">>> [Step 3] 综合评价...")
    
    # 标注金标准
    merged_df['Is_Balanced_Lead'] = (
        (merged_df['Balanced_Score'] > 4.5) & 
        (merged_df['hERG'] < 0.5) & 
        (merged_df['AMES'] < 0.3)
    ).astype(int)

    features = ['Balanced_Score', 'QED', 'SAScore', 'Fsp3', 'HIA', 'hERG', 'AMES']
    X = merged_df[features]
    y = merged_df['Is_Balanced_Lead']

    if len(y.unique()) < 2:
        print("    ! 警告: 样本多样性不足，使用基础平衡得分替代。")
        merged_df['AI_Balance_Score'] = merged_df['Balanced_Score'] / 10
        return merged_df, None

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    merged_df['AI_Balance_Score'] = rf.predict_proba(X)[:, 1]
    importances = dict(zip(features, rf.feature_importances_))
    return merged_df, importances

# --- 5. 主流水线 (Pipeline) ---
def run_drug_discovery_pipeline(input_path, output_path, target_dict):
    """
    串联所有模块。
    """
    df_raw = pd.read_csv(input_path)
    smiles_list = df_raw.iloc[:, 0].tolist()
    
    # 步骤 1: 活性
    df_act = screen_affinity(smiles_list, target_dict)
    # 步骤 2: 毒性
    df_drug = evaluate_druggability(smiles_list)
    # 步骤 3: 合并与 AI 决策
    merged_df = df_act.join(df_drug, how='inner')
    final_df, importances = apply_ai_ranking(merged_df)
    
    # 保存结果
    final_df.sort_values(by='AI_Balance_Score', ascending=False).to_csv(output_path)
    print(f"评估完成！结果保存至: {output_path}")
    return final_df

def get_target_sequences(local_fasta_path):

    id_a = input("请输入 Target_A 的 UniProt ID (e.g.P0DTD1): ").strip()
    id_b = input("请输入 Target_B 的 UniProt ID (e.g.P12345): ").strip()

    if not id_a or not id_b:
        print("输入错误：ID 不能为空。")
        sys.exit(1)

    target_ids = {"Target_A": id_a, "Target_B": id_b}
    targets = {}

    for label, uid in target_ids.items():
        sequence = ""
        
        # 本地检索
        if os.path.exists(local_fasta_path):
            with open(local_fasta_path, 'r') as f:
                found = False
                for line in f:
                    if line.startswith('>'):
                        # 匹配 UniProt Header 格式: >db|ID|EntryName
                        if f"|{uid}|" in line or line.split()[0].endswith(uid):
                            found = True
                            continue
                        elif found:
                            break # 找到下一个序列标识符，停止
                    if found:
                        sequence += line.strip()
        
        # 如果本地未找到, 再联网检索
        if not sequence:
            print(f"    [本地未找到] 正在从 UniProt 联网下载 {uid}...")
            try:
                url = f"https://rest.uniprot.org/uniprotkb/{uid}.fasta"
                response = requests.get(url, timeout=10)
                if response.ok:
                    # 去掉第一行标题，合并其余序列
                    sequence = "".join(response.text.splitlines()[1:])
            except Exception as e:
                print(f"    [网络错误] 访问失败: {e}")

        # -检查
        if sequence:
            targets[label] = sequence
            origin = "本地" if not sequence.startswith("http") else "联网" # 简单标识
            print(f"    [就绪] {label} ({uid}) 长度: {len(sequence)}")
        else:
            print(f"    [错误] 无法获取 {uid} 的序列，任务终止。")
            sys.exit(1)

    print("靶点数据准备完毕\n")
    for name, sequence in targets.items():
        print(f"靶点名称: {name}")
        print(f"氨基酸序列: {sequence}")
        print("-" * 20)
    return targets

if __name__ == "__main__":
    # 双靶点
    targets = get_target_sequences("../uniprot_sprot.fasta")
    
    # 先导化合物
    smiles_path = '../Data/input/a-10.csv'
    df_input = pd.read_csv(smiles_path)
    smiles_list = df_input.iloc[:, 0].tolist()
    
    # 亲和力
    affinity_results = screen_affinity(smiles_list, targets)
    
    # 成药性
    druggability_results = evaluate_druggability(smiles_list)
    
    merged_df = affinity_results.join(druggability_results, how='inner')
    # 综合评分
    final_df, importances = apply_ai_ranking(merged_df)
      
    final_ranked = final_df.sort_values(by='AI_Balance_Score', ascending=False)
    print(final_ranked[['AI_Balance_Score', 'Balanced_Score', 'Druggability_Score', 'Status']].head(5))
    
    # 保存到本地
    output_path = '../Data/output/result.csv'
    final_ranked.to_csv(output_path)
    print(f"结果保存至: {output_path}")