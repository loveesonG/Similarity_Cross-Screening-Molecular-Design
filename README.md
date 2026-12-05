# MASH 多靶点相似性交叉筛选与分子设计

> 本项目针对 MASH（代谢相关脂肪性肝炎）研究场景，实现**双靶点分子设计**全流程：从已知活性化合物出发，通过相似性交叉筛选生成候选分子，经化学过滤、ADMET 评估、蛋白-配体亲和力预测，最终输出可直接用于对接/评分的优先化分子集合。

---

## 目录

- [1. 项目概述](#1-项目概述)
- [2. 环境配置](#2-环境配置)
- [3. 项目目录结构](#3-项目目录结构)
- [4. 模块依赖关系](#4-模块依赖关系)
- [5. 入口脚本详解](#5-入口脚本详解)
- [6. src 模块说明](#6-src-模块说明)
- [7. Vendored 包详解](#7-vendored-包详解)
- [8. 完整 Pipeline 链路](#8-完整-pipeline-链路)
- [9. 输入格式说明](#9-输入格式说明)
- [10. 输出文件说明](#10-输出文件说明)
- [11. 常用运行命令](#11-常用运行命令)

---

## 1. 项目概述

本项目的核心问题是：**给定两个靶点各自的已知活性化合物集合，如何系统地设计出同时对两个靶点具有潜在活性的新分子？**

解决思路：

1. 对两个靶点的化合物库做两两相似性筛选（Tanimoto ≥ 阈值），找到"相似对"。
2. 对每对相似分子，用两种策略生成新分子：**MCS 骨架融合**（提取最大公共子结构）和 **Linker 片段连接**（BRICS 分解后重新连接）。
3. 对生成分子施加严格化学过滤（MW、RotBonds、SA Score、QED、PAINS）。
4. 进一步做 ADMET 硬性红线过滤和 PLAPT 蛋白-配体亲和力评分。
5. 多目标 4D Pareto 优化 + Butina 聚类，输出多样性优先化分子集合。

---

## 2. 环境配置

```bash
conda env create -f environment.yml

# 网络较慢时可使用 --solver=libmamba 提速：
conda env create -f environment.yml --solver=libmamba

# 激活 mol-desg 环境
conda activate mol-desg
```

| 关键依赖        | 版本              | 用途                                 |
| --------------- | ----------------- | ------------------------------------ |
| Python          | 3.11              | 运行时                               |
| PyTorch         | 2.5.0 (CUDA 12.1) | PLAPT 模型推理                       |
| RDKit           | latest            | 化学信息学核心                       |
| transformers    | 4.46.3            | ProtBERT / ChemBERTa 编码器          |
| huggingface-hub | 0.28.1            | HF 模型下载（admet-ai 要求固定版本） |
| admet-ai        | local             | ADMET 性质预测                       |
| onnxruntime-gpu | latest            | PLAPT ONNX 推理加速                  |

> `huggingface-hub` 版本固定为 `0.28.1`，因为 `admet-ai` 对更高版本存在兼容性问题。
>
> `CUDA` 非必需，`PLAPT` 在 `torch.cuda.is_available()` 为 `False` 时自动回退到 `CPU`。

---

## 3. 项目目录结构

```text
molecular-design/
│
├── README.md                        # 本文件
├── environment.yml                  # Conda 环境定义
├── main.py                          # 统一入口（design / evaluate 子命令）
│
├── scripts/
│   └── prepare_test_subset.py       # 预过滤原始输入（按 MW/RotBonds/SA/QED 筛选）
│
├── configs/                         # 全局参数配置
│   ├── params.py                    # 阈值、池大小等常量
│   └── schema.py                    # 数据结构定义
│
├── src/                             # 核心业务模块
│   ├── design/
│   │   └── engine.py                # 设计引擎（MCS 骨架融合 + BRICSBuild 增强 Linker）
│   ├── generation/
│   │   └── candidates.py            # 多进程候选分子生成（process_chunk）
│   ├── mol_utils/
│   │   └── chem.py                  # 分子工具：指纹、SA Score、PAINS、化学过滤
│   ├── pipeline_io/
│   │   └── input_loader.py          # 输入加载与标准化（prepare_dual_input_pool）
│   ├── postprocess/
│   │   ├── output.py                # 后处理：含 ADMET/PLAPT 完整流程
│   │   ├── evaluator.py             # 独立评价模块（evaluate_molecules）
│   │   └── ranking.py               # 4D Pareto 排序 + Butina 聚类
│   ├── admet/
│   │   └── evaluator.py             # ADMET 懒加载、硬红线过滤
│   ├── plapt/
│   │   └── scorer.py                # PLAPT 懒加载、批量亲和力预测、序列获取
│   ├── scoring/
│   │   └── sa_score.py              # SA Score 计算（片段频率表）
│   └── custom/                      # Vendored 第三方依赖
│       ├── plapt_vendor/            # PLAPT 亲和力预测（本地 fork）
│       │   ├── plapt.py
│       │   ├── models/              # ONNX 模型文件
│       │   ├── hf_cache/            # HuggingFace 模型缓存
│       │   └── embedding_cache/     # 蛋白/分子嵌入磁盘缓存
│       ├── admet_vendor/            # admet-ai 本地安装包
│       │   └── admet_ai/
│       ├── uniprot_sprot.fasta      # Swiss-Prot 本地 FASTA（离线序列查询）
│       └── data/                    # 辅助数据
│
├── data/                            # 全量输入数据
│   ├── processed/
│   │   ├── merged_results_Q96RI1_v2.csv
│   │   └── merged_results_P04035_v2.csv
│   └── raw/
│       └── integrated_scored_specified_mash.tsv
│
├── tests/                           # 预过滤后的测试/运行数据集
│   ├── merged_results_Q96RI1_v2_filtered.csv
│   ├── merged_results_P04035_v2_filtered.csv
│   ├── merged_results_Q96RI1_v2_test.csv
│   └── merged_results_P04035_v2_test.csv
│
├── outputs/                         # 运行输出
│   ├── test/
│   ├── test_filtered/
│   ├── P04035_vs_Q96RI1/
│   └── eval_single/
│
└── log/                             # 运行日志
```

---

## 4. 模块依赖关系

```text
main.py                      ← 统一入口（design / evaluate 子命令）

共用模块（src/）：
  configs.params              ← 全局常量
  pipeline_io.input_loader    ← 输入加载
  generation.candidates       ← 多进程生成
  design.engine               ← 设计引擎（MCS + BRICSBuild）
  postprocess.output          ← 后处理
  postprocess.evaluator       ← 独立评价（evaluate 子命令使用）
  postprocess.ranking         ← 4D Pareto + Butina 聚类
  admet.evaluator             ← ADMET 懒加载（sys.path → src/custom/admet_vendor）
  plapt.scorer                ← PLAPT 懒加载（importlib → src/custom/plapt_vendor）
  scoring.sa_score            ← SA Score
  mol_utils.chem              ← 分子工具

Vendored（src/custom/）：
  plapt_vendor/plapt.py       ← Plapt 类（ProtBERT + ChemBERTa + ONNX）
  admet_vendor/admet_ai/      ← ADMETModel（Chemprop-RDKit）
```

---

## 5. 入口脚本详解

### `main.py design` — 双靶点完整 pipeline

双靶点完整 pipeline，含 BRICS 增强 Linker、ADMET 硬红线过滤、PLAPT 亲和力评分、4D Pareto。

```text
--input-files FILE_A FILE_B   两个靶点输入文件（必填）
--out-file PATH               输出路径（必填）
--threshold FLOAT             Tanimoto 阈值（默认 0.4）
--workers INT                 进程数（0=自动）
--pareto-top-n INT            Pareto 池大小（默认 500）
--cluster-similarity FLOAT    Butina 聚类阈值（默认 0.35）
--reps-per-cluster INT        每簇代表数（默认 2）
--handoff-size INT            最终交付数（默认 100）
--uniprot-a ID                靶点 A 的 UniProt ID
--uniprot-b ID                靶点 B 的 UniProt ID
--fasta-a PATH                靶点 A 本地 FASTA（优先于在线查询）
--fasta-b PATH                靶点 B 本地 FASTA
--target-a-label STR          靶点 A 显示名称
--target-b-label STR          靶点 B 显示名称
```

---

### `main.py evaluate` — 独立评价模块

对已有候选分子（含 `Design_SMILES` 或指定列的 CSV）单独执行 ADMET + PLAPT + Pareto 评价，无分子生成步骤，支持 single / double 两种模式。

```text
--input-file PATH             输入 CSV（必填）
--mode single|double          评价模式（必填）
--out-file PATH               输出路径（必填）
--smiles-col STR              SMILES 列名（默认 Design_SMILES）
--uniprot-a/b ID              靶点 UniProt ID
--fasta-a/b PATH              本地 FASTA
--target-a/b-label STR        靶点显示名称
（后处理参数同 design 子命令）
```

---

### `scripts/prepare_test_subset.py` — 输入预过滤（运行前执行一次）

从 `data/processed/` 读取全量数据，按 MW/RotBonds/SA/QED 过滤后取 top-N，输出至 `tests/`，供主流程使用。

```text
--top-n INT    每个靶点保留分子数（默认 2500）
```

---

## 6. src 模块说明

### `design/engine.py` — 设计引擎

| 函数 | 功能 |
| ---- | ---- |
| `design_engine(mol_a, mol_b, strategy)` | MCS 骨架融合 或 BRICSBuild 增强片段连接 |
| `validate_designed_mol(mol, props)` | 硬性化学门槛过滤 |

### `generation/candidates.py`

| 函数 | 功能 |
| ---- | ---- |
| `process_chunk(args_pack)` | 多进程 worker：对一批分子对执行相似性筛选 + 设计 + 化学过滤 |
| `pair_id_of(ta, tb)` | 生成靶点对标识符 |

### `mol_utils/chem.py`

分子工具集：Morgan 指纹、SA Score、PAINS 过滤、`validate_designed_mol()`、`calculate_props()`。

### `pipeline_io/input_loader.py`

| 函数 | 功能 |
| ---- | ---- |
| `prepare_dual_input_pool(file_a, file_b, threshold)` | 加载、去盐、过滤、计算指纹，返回分子池和统计信息 |

### `postprocess/output.py` — 后处理

| 函数 | 功能 |
| ---- | ---- |
| `analyze_pair_results(...)` | 完整后处理：去重 → ADMET → PLAPT → 4D Pareto → 聚类 → handoff |
| `build_output_paths(out_file)` | 构建 5 个输出文件路径 |
| `build_delivery_wide_table(df)` | 格式化最终交付宽表 |

> **注**：`analyze_pair_results()` 在执行 ADMET/PLAPT 评估后，会将评估结果通过 `Design_SMILES` 键合并回全候选集，确保 `Final_Status` 列（Pass / Fail_Chemistry / Fail_ADMET / NotRun）在 `all_candidates.csv` 中正确标注。

### `postprocess/evaluator.py`

| 函数 | 功能 |
| ---- | ---- |
| `evaluate_molecules(df, mode, ...)` | 对输入 DataFrame 执行 ADMET + PLAPT + Pareto 评价 |
| `build_delivery_wide_table_single(df)` | 单靶点精简宽表 |

### `admet/evaluator.py`

懒加载 `ADMETModel`（`src/custom/admet_vendor/`），提供 `evaluate_admet(smiles)` 和硬红线过滤。

### `plapt/scorer.py`

懒加载 `Plapt`（`src/custom/plapt_vendor/`），提供 `predict_affinity_batch()` 和 `get_target_sequence()`。

### `scoring/sa_score.py`

SA Score 计算，基于片段频率表（RDKit 内置数据）。

### `configs/params.py`

全局常量，所有入口脚本和模块均从此处读取默认值：

| 常量 | 默认值 | 含义 |
| ---- | ------ | ---- |
| `MIN/MAX_MOL_WEIGHT` | 250 / 800 | 设计分子 MW 范围 |
| `MIN_HEAVY_ATOMS` | 15 | 重原子数下限 |
| `MIN/MAX_ROTATABLE_BONDS` | 2 / 10 | 可旋转键范围 |
| `SA_SCORE_CUTOFF` | 7.5 | SA Score 上限 |
| `QED_CUTOFF` | 0.35 | QED 下限 |
| `PARETO_TOP_N` | 500 | Pareto 池大小 |
| `CLUSTER_SIMILARITY_THRESHOLD` | 0.35 | Butina 聚类阈值 |
| `REPRESENTATIVES_PER_CLUSTER` | 2 | 每簇代表数 |
| `HANDOFF_SIZE` | 100 | 最终交付数 |

---

## 7. Vendored 包详解

### `src/custom/plapt_vendor/` — PLAPT 蛋白配体亲和力预测

基于 Rostlab/prot_bert + ChemBERTa + ONNX 亲和力头的本地 fork。

```text
输入：蛋白序列 + 分子 SMILES
    ↓
[ProtBERT]    → 蛋白嵌入
[ChemBERTa]   → 分子嵌入
    ↓
[ONNX affinity_predictor.onnx]
    ↓
反归一化（mean=6.513, scale=1.561）→ neg_log10_affinity_M + affinity_uM
```

嵌入结果缓存于 `embedding_cache/`，HuggingFace 模型缓存于 `hf_cache/`。

> **缓存修复说明**：`plapt.py` 已对所有 `from_pretrained()` 调用显式传入 `cache_dir`，并设置 `HF_HOME`、`HUGGINGFACE_HUB_CACHE`、`TRANSFORMERS_CACHE` 环境变量指向 `hf_cache/`。若未应用此修复，即使缓存存在也会报 `OSError: Can't load tokenizer for 'Rostlab/prot_bert'`。

### `src/custom/admet_vendor/` — ADMET-AI 性质预测

admet-ai 本地安装包，基于 Chemprop-RDKit 集成模型，在 TDC 数据集上训练。

预测属性覆盖：HIA（人肠道吸收）、BBB 穿透性、CYP 酶抑制、AMES 致突变性、hERG 心脏毒性、DILI 肝毒性等。

**ADMET 硬性红线（任一超标 → Fail）：**

| 指标 | 阈值 |
| ---- | ---- |
| AMES 致突变性 | > 0.5 |
| hERG 心脏毒性 | > 0.5 |
| DILI 药物性肝损伤 | > 0.5 |
| BBB 血脑屏障穿透 | > 0.5 |

---

## 8. 完整 Pipeline 链路

### 主流程（`main.py design`）

```text
输入：FILE_A.csv + FILE_B.csv
    ↓
[Step 0] 输入预过滤（scripts/prepare_test_subset.py，运行一次）
    按 MW/RotBonds/SA/QED 筛选，输出至 tests/
    ↓
[1] 输入加载与标准化（prepare_dual_input_pool）
    RDKit 解析 → 去盐 → MW/原子数过滤 → Morgan 指纹
    ↓
[2] 相似性筛选 + 分子设计（多进程 process_chunk）
    Tanimoto ≥ threshold → MCS 骨架融合 / BRICSBuild Linker
    ↓
[3] 硬性化学过滤（validate_designed_mol）
    MW [250,800] / 重原子≥15 / RotBonds [2,10] / SA≤7.5 / QED≥0.35 / PAINS / 3D 可嵌入
    ↓
[4] 去重（canonical SMILES 为键）
    ↓
[5a] ADMET 评估（HIA / hERG / AMES / DILI / BBB）
[5b] PLAPT 亲和力评分（Score_1 / Score_2 / Affinity_Balance）
[5c] Final_Status 标注（结果合并回全候选集后标注）
     Chem Pass + ADMET Pass + PLAPT Pass → "Pass"
     Chem Pass + ADMET Fail             → "Fail_ADMET"
     Chem Pass + 模型不可用             → "NotRun"
     化学过滤未通过                     → "Fail_Chemistry"
    ↓
[6] 4D Pareto 前沿分配（Score_1↑, Score_2↑, HIA↑, SA↓）
    ↓
[7] Butina 聚类（distance = 1 − Tanimoto）
    ↓
[8] Handoff 选择（轮询各簇，上限 handoff_size）
    ↓
输出：5 个 CSV
```

### 独立评价流程（`main.py evaluate`）

跳过 [Step 0]～[4]，直接从已有分子 CSV 进入 [5a] ADMET 起，支持 single（单靶点）和 double（双靶点）模式。

---

## 9. 输入格式说明

**支持格式：** CSV 或 TSV，分隔符自动检测。

**SMILES 列识别（按优先级）：**

| 列名 | 说明 |
| ---- | ---- |
| `molecular_smiles` | 首选 |
| `Hit_SMILES` / `hit_smiles` | 次选 |
| `smiles` | 次选 |
| 任何包含 `smile` 的列名 | 兜底匹配 |

可用 `--smiles-col` 手动指定。

**靶点列识别：**

| 列名 | 说明 |
| ---- | ---- |
| `target_uniprot_id` | 首选 |
| `Query_ID` / `query_id` / `uniprot_id` | 次选 |

**输入过滤（加载时自动应用）：** MW > 850、重原子数 > 60、SMILES 无法解析 → 丢弃。

---

## 10. 输出文件说明

每次运行产生 5 个 CSV，以 `--out-file` 路径为基础派生：

| 后缀 | 内容 | 典型行数 |
| ---- | ---- | -------- |
| `.csv` | 最终交付集（聚类代表，含所有评分列） | ≤ handoff_size（默认 100） |
| `.wide.csv` | 宽表交付（精简列，直接用于对接/评分） | 同上 |
| `.all_candidates.csv` | 全候选集（含 Final_Status 标注） | 数万至数十万 |
| `.pareto_clustered.csv` | Pareto top-N 经 Butina 聚类后的结果 | ≤ PARETO_TOP_N（默认 500） |
| `.pair_summary.csv` | 每个靶点对的处理统计 | 1 行（双输入） |

**`all_candidates.csv` 中 `Final_Status` 说明：**

| 状态 | 含义 |
| ---- | ---- |
| `Pass` | 通过化学过滤 + ADMET + PLAPT 全部评估 |
| `Fail_Chemistry` | 化学过滤未通过（MW/SA/QED/PAINS 等） |
| `Fail_ADMET` | 通过化学过滤但 ADMET 硬红线超标 |
| `NotRun` | 通过化学过滤但模型不可用或预测失败 |

---

## 11. 常用运行命令

所有命令均以后台方式运行，日志写入 `log/` 目录。

先保证存在 conda 环境 mol-desg，之后给出的示例命令也可以按下面格式运行：

```bash
conda activate mol-desg
nohup python3 xx --xx xx ...
```

**Step 0 — 输入预过滤（首次运行前执行一次）：**

```bash
nohup conda run -n mol-desg python scripts/prepare_test_subset.py --top-n 2500 \
  > log/run_prepare.log 2>&1 &
```

**主流程 — 双靶点完整 pipeline（推荐）：**

```bash
nohup conda run -n mol-desg python main.py design \
  --input-files tests/merged_results_Q96RI1_v2_filtered.csv \
                tests/merged_results_P04035_v2_filtered.csv \
  --out-file outputs/test/Result_test_handoff.csv \
  --uniprot-a Q96RI1 --uniprot-b P04035 \
  --fasta-a src/custom/uniprot_sprot.fasta \
  > log/run_test.log 2>&1 &
```

**全量数据运行 — 双靶点完整 pipeline（data/processed 全量输入）：**

```bash
nohup conda run -n mol-desg python main.py design \
  --input-files data/processed/merged_results_Q96RI1_v2.csv \
                data/processed/merged_results_P04035_v2.csv \
  --out-file outputs/P04035_vs_Q96RI1/Result_full_handoff.csv \
  --uniprot-a Q96RI1 --uniprot-b P04035 \
  --fasta-a src/custom/uniprot_sprot.fasta \
  > log/run_full.log 2>&1 &
```

**独立评价 — 单靶点（ADMET + PLAPT，无生成步骤）：**

```bash
nohup conda run -n mol-desg python main.py evaluate \
  --input-file tests/merged_results_P04035_v2_filtered.csv \
  --mode single \
  --smiles-col Hit_SMILES \
  --out-file outputs/eval_single/Result_single_P04035.csv \
  --uniprot-a P04035 \
  --fasta-a src/custom/uniprot_sprot.fasta \
  > log/run_eval_single_P04035.log 2>&1 &
```

**独立评价 — 双靶点（对已生成候选分子重新评价）：**

```bash
nohup conda run -n mol-desg python main.py evaluate \
  --input-file outputs/test/Result_test_handoff.all_candidates.csv \
  --mode double \
  --out-file outputs/eval_double/Result_eval.csv \
  --uniprot-a Q96RI1 --uniprot-b P04035 \
  --fasta-a src/custom/uniprot_sprot.fasta \
  > log/run_eval_double.log 2>&1 &
```

**查看实时日志：**

```bash
tail -f log/run_test.log
```

**通用可调参数：**

```bash
--threshold 0.4            # Tanimoto 相似度阈值
--workers 8                # 并行进程数（0=自动）
--pareto-top-n 500         # Pareto 池大小
--cluster-similarity 0.35  # Butina 聚类阈值
--handoff-size 100         # 最终交付分子数
```
