# 两组靶点先导化合物的相似性交叉筛选
## 概述
本项目旨在针对 MASH（代谢相关脂肪性肝炎）涉及的复杂网络，利用计算化学方法进行**大规模、高通量**的多靶点协同药物设计。主要流程包括：双靶点A与B先导库 -> 分子标准化+指纹生成 -> 跨库Tanimoto相似性矩阵计算 -> 高相似度交叉对筛选（A&B），共同药效团/骨架识别 -> 多靶分子设计 -> 合成可行性+结构合理性过滤

### 版本说明
+ version：1.0：支持初始功能

## 所需依赖
### 环境依赖
```python
# 1. 创建环境
conda create -n cheminfo python=3.9

# 2. 激活环境
conda activate cheminfo

# 3. 安装核心库
conda install -c conda-forge rdkit pandas tqdm numpy
```

推荐在Linux服务器下运行，核心依赖为_Rdkit _与 _Multiprocessing_

### 数据依赖
+ integrated_scored_specified_mash.tsv：MASH相关靶点对应化合物的整合
+ P04035.chembl36_target_uniprot_lead_smiles.tsv、P43220.chembl36_target_uniprot_lead_smiles.tsv、Q96RI1.chembl36_target_uniprot_lead_smiles.tsv、Q13085.chembl36_target_uniprot_lead_smiles.tsv：测试靶点先导库

## 核心算法
1. 为了解决“多肽/大分子导致的计算死锁问题”，考虑引入了对于数据的智能过滤与排序

在进入计算循环前，对数据进行严格清洗：

+ **剔除巨型分子 (Giant Removal)**:
    - **规则**: `MW > 850` 或 `HeavyAtoms > 60`。
    - **目的**: 直接过滤掉 GLP-1 受体的多肽配体和 mTOR 的雷帕霉素类大环，这些分子不适合作为小分子药物设计的起始片段，且会拖垮 MCS 算法。
+ **按难度排序 (Sort by Complexity)**:
    - **逻辑**: 将所有分子按原子数从少到多排序 (`Ascending Order`)。
    - **效果**: 优先计算简单的小分子，确保程序启动即有产出；复杂的分子留到最后处理。
2. 相似性筛选：默认设置针对Tanimoto相似度`>0.5`的配对进行设计
3. 生成策略：
+ **Scaffold Merging (骨架融合)**: 当相似度 > 0.85，融合公共骨架。
+ **Fragment Linking (片段连接)**: 当相似度 0.35 - 0.85，提取最大活性片段，通过乙基连接子 (`-CC-`) 拼接。
4. 熔断机制：

考虑引入MCS超时控制

+ 执行 `rdFMCS` 寻找公共骨架时，强制设定 `timeout=1s`。
+ 效果: 一旦遇到复杂的稠合环体系（如 ACC1 的 Soraphen A 类似物）导致计算停滞，脚本会立即放弃该分子，避免进程挂起。	

## 过滤标准
| 维度 | 参数指标 | 阈值/规则 | 依据 |
| --- | --- | --- | --- |
|  基础性质   |  Molecular Weight   |  ≤ 800   |  确保口服生物利用度潜力   |
|  安全性   |  Structural Alerts   |  无 PAINS/毒性基团   |  剔除醌、迈克尔受体、硝基、过氧化物等   |
|  可合成性   |  SA_Proxy   |  BertzCT 相关   |  基于复杂度的快速评估，剔除难以合成的结构   |
| 药代动力 |  Lipinski Violations   |  ≤ 2   |  允许适度突破五规则，但不能过度   |
|  类药性   |  QED Score   |  0.0 - 1.0   |  综合打分，越高越好   |


## 使用指南
 本流程设计为在服务器后台运行，支持断点续传（追加写入），允许2种模式运行  。

### 单文件模式
支持输入为一个包含所有靶点数据的整合大文件，如`integrated_scored_specified_mash.tsv`， 脚本会自动识别不同的 `target_uniprot_id`，生成所有两两组合（C(n,2)），并批量完成设计。

输入文件要求： 必须包含 target_uniprot_id 和 molecular_smiles 两列。

运行命令（后台静默运行，CPU多核并行计算）：

```shell
nohup python multi_target_design_v5_single_input.py \
  --input-file Database/integrated_scored_specified_mash.tsv \
  --out-file Results/Candidates__MASH_Stream.csv \
  --threshold 0.5 \
  --workers 0 > run.log 2>&1 &
```

参数说明**：**

+ `--input-file`: 整合的 TSV 数据文件路径。
+ `--out-file`: 输出结果 CSV 保存路径。
+ `--threshold`: 相似度阈值，默认 0.5。

监控管理：

+  查看进度 ：`tail -f run.log`
+  查看产出 ：`wc -l Results/Candidates__MASH_Stream.csv`
+  终止进程  ：`ps -ef | grep python` 找到 PID 后 `kill -9 [PID]`

### 双文件模式
 适用于不同靶点的数据存储在不同文件中的情况（如 `Q96RI1.chembl36_target_uniprot_lead_smiles.tsv` 和 `P43220.chembl36_target_uniprot_lead_smiles.tsv`），支持批量运行。

1. 批量运行可以使用提供的`run_batch.sh`，其会保存对应日志`run.log`可供我们查看

```shell
# 赋予执行权限
chmod +x run_batch.sh

# 运行脚本 (可在脚本内修改文件名配置)
./run_batch.sh
```

2. 手动运行则可以选择脚本`multi_target_design_v4.py`，参数说明与上面单文件模式脚本一致

```shell
python multi_target_design_v4.py --input-files Database/Q13085.chembl36_target_uniprot_lead_smiles.tsv Database/Q96RI1.chembl36_target_uniprot_lead_smiles.tsv --out-file Results/Candidates__Q96RI1_VS_Q13085_035.csv --threshold 0.35
```

## 结果解读
输出宽表字段说明如下：

---

### 来源溯源
| 列名 | 含义 |
| --- | --- |
| `Target_A` / `Target_B` | 两个靶点的 UniProt ID，代表该设计分子是为哪两个靶点同时设计的 |
| `Parent_A_Idx` / `Parent_B_Idx` | 在原始输入库中，两个亲本分子的行索引，可回溯来源 |
| `Similarity` | 两个亲本分子之间的 Tanimoto 相似性（Morgan 指纹），范围 0~1，越高越相似 |


---

### 设计结果
| 列名 | 含义 |
| --- | --- |
| `Design_SMILES` | **核心列**，设计分子的 SMILES 字符串，直接用于对接输入 |
| `Method` | 生成方法：`Scaffold_Merge`（MCS 骨架融合）或 `Fragment_Linker`（BRICS 片段连接） |
| `Filter_Status` | **首要筛选列**，`Pass` 表示通过所有过滤器，可直接对接；`Fail: xxx` 说明被哪条规则淘汰 |


---

### 合成可行性（第一优先级）
| 列名 | 含义 |
| --- | --- |
| `SA_Score` | 合成可及性评分（1~10），**越低越容易合成**，已作为排序第一优先级，优先对接低分子 |


---

### 理化性质
| 列名 | 含义 |
| --- | --- |
| `MW` | 分子量（Da），过滤范围已限定在合理区间，避免太小或太大 |
| `LogP` | 脂水分配系数，反映亲脂性，过高会导致溶解度差 |
| `QED` | 类药性综合评分（0~1），**越高越像药**，排序第二优先级 |
| `HBD` | 氢键供体数（Lipinski 规则：≤ 5） |
| `HBA` | 氢键受体数（Lipinski 规则：≤ 10） |
| `TPSA` | 极性表面积（Å²），影响膜渗透性，口服药通常 < 140 |
| `Lipinski_Violations` | 违反 Lipinski 五规则的条数，0 最好，≤ 1 可接受 |
| `RotBonds` | 可旋转键数，已过滤到合理范围，避免对接构象爆炸 |
| `HeavyAtoms` | 重原子数，反映分子大小 |


---

### 对接操作建议
1. 只取 `Filter_Status == Pass` 的行
2. 按 `SA_Score` 升序、`QED` 降序优先排列（文件已预排好）
3. `Design_SMILES` 直接导入对接软件（Glide / AutoDock / Vina 均支持 SMILES 输入）



