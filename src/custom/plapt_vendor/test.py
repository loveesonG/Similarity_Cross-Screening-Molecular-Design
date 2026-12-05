import warnings
import io
import os
import pandas as pd
from contextlib import redirect_stdout
import onnxruntime as ort
from transformers import logging as transformers_logging

# 在线下载的模型路径
os.environ['HUGGINGFACE_HUB_CACHE'] = '/root/System/Code/plapt/hf_cache'
warnings.filterwarnings("ignore")
ort.set_default_logger_severity(3)
transformers_logging.set_verbosity_error()

from plapt import Plapt

# 数据准备
target_sequences = {
    "Target_A": "APTAPSIDMYGSNNL", 
    "Target_B": "PIFLNVLEAIEPGVVC"
}

df_input = pd.read_csv('/root/data_smiles/a-10.csv')
lead_compounds = df_input.iloc[:, 0].tolist()

with redirect_stdout(io.StringIO()):
    plapt = Plapt()

all_results = []
for name, seq in target_sequences.items():
    current_sequences = [seq] * len(lead_compounds)
    affinities = plapt.predict_affinity(current_sequences, lead_compounds)
    
    for i, score in enumerate(affinities):
        # 自动处理字典或数值返回
        if isinstance(score, dict):
            val = score.get('affinity', list(score.values())[0])
        else:
            val = score
            
        all_results.append({
            "Compound_SMILES": lead_compounds[i],
            "Target": name,
            "Affinity_pKd": round(float(val), 4)
        })

# 构建多靶点对比表格
df = pd.DataFrame(all_results)
comparison_table = df.pivot(index="Compound_SMILES", columns="Target", values="Affinity_pKd")

# 计算多靶点平衡得分 (均值 - 绝对差异)
comparison_table['Difference(A-B)'] = comparison_table['Target_A'] - comparison_table['Target_B']
comparison_table['Abs_Difference'] = comparison_table['Difference(A-B)'].abs()

# 平衡得分：均值越高、绝对差异越小，得分越高
comparison_table['Balanced_Score'] = (
    (comparison_table['Target_A'] + comparison_table['Target_B']) / 2 
    - comparison_table['Abs_Difference']
)

# 按平衡得分降序排列并保存
ranked_table = comparison_table.sort_values(by='Balanced_Score', ascending=False)

print("\n--- 优化后的多靶点平衡排序结果 ---")
print(ranked_table)

# 保存至本地
ranked_table.to_csv("/root/System/Data/a.csv")