import torch
import argparse
import numpy

# 允许加载这些“非张量”类型
torch.serialization.add_safe_globals([
    argparse.Namespace, 
    numpy.core.multiarray._reconstruct,
    numpy.ndarray,
    numpy.dtype
])

import os
import pandas as pd
import warnings
from rdkit import Chem
# FilterCatalog 禁忌官能团
from rdkit.Chem import Descriptors, QED, Lipinski, FilterCatalog
# SA_Score 合成性分数 
from rdkit.Chem import RDConfig
import sys
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer

warnings.filterwarnings("ignore")
from admet_ai import ADMETModel

class Drug:
    def __init__(self):
        self.admet_model = ADMETModel()
        # 初始化 PAINS 过滤器
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        self.pains_catalog = FilterCatalog.FilterCatalog(params)

    def evaluate(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if not mol: return None
        
        # 1. 调用 ADMET-AI 预测
        p = self.admet_model.predict(smiles=smiles)
        
        # 2. RDKit 计算补充指标
        fsp3 = Lipinski.FractionCSP3(mol)
        has_pains = self.pains_catalog.HasMatch(mol)
        sa_score = sascorer.calculateScore(mol) if sascorer else 5.0
        
        # 3. 综合打分逻辑 (0-100)
        score = 70 # 基础分
        reasons = []

        # --- 安全性过滤 (最重要) ---
        if p['AMES'] > 0.5: score -= 40; reasons.append("AMES_Toxic")
        if p['hERG'] > 0.5: score -= 30; reasons.append("hERG_Risk")
        if has_pains: score -= 20; reasons.append("PAINS_Hit")
        
        # --- 质量加分/扣分 ---
        if p['QED'] > 0.65: score += 10 # 优秀的类药性
        if p['HIA_Hou'] > 0.8: score += 10 # 良好的肠吸收
        if sa_score > 4.5: score -= 15; reasons.append("High_SA_Score") # 合成太难
        if fsp3 < 0.3: score -= 5; reasons.append("Low_Fsp3") # 分子太“扁平”
        
        # 4. 最终状态判定
        status = "Green" # 推荐
        if score < 60: status = "Red" # 放弃
        elif score < 80 or reasons: status = "Yellow" # 需优化
        
        return {
            "SMILES": smiles,
            "Total_Druggability_Score": max(0, min(100, score)),
            "Status": status,
            "QED": round(p['QED'], 3),
            "SAScore": round(sa_score, 2),
            "Fsp3": round(fsp3, 2),
            "HIA": round(p['HIA_Hou'], 3),
            "hERG": round(p['hERG'], 3),
            "AMES": round(p['AMES'], 3),
            "Issues": ", ".join(reasons) if reasons else "None"
        }

evaluator = Drug()
df_input = pd.read_csv('/root/data_smiles/a-10.csv')
smiles_list = df_input.iloc[:, 0].tolist()
results = [evaluator.evaluate(s) for s in smiles_list]

df_report = pd.DataFrame(results)
print("\n--- 成药性专项评估报告 ---")
print(df_report.sort_values(by="Total_Druggability_Score", ascending=False))

# 保存报告
df_report.to_csv("/root/System/Data/b.csv", index=False)