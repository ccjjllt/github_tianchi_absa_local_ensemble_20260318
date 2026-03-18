# 天池评论 ABSA 本地集成优化记录（2026 年 3 月）

本仓库是一个独立快照，记录了在硬件受限（8GB 显存级别）、非 LLM、本地 pipeline 条件下，对天池评论 ABSA 四元组抽取任务进行优化的过程与结果。

## 1. 优化目标

本轮优化主要围绕以下方向提升离线 F1：

- 固定数据划分 + 多种子训练
- 多模型加权集成
- 配对分数阈值与 top-k 参数搜索

## 2. 算法方案与模型结构

### 2.1 总体框架（两阶段）

本项目采用“两阶段 ABSA”：

1. 实体抽取阶段（Entity）
   - 模型：`AutoModelForTokenClassification`（MacBERT/同结构 backbone）
   - 标注体系：BIO 五类标签 `O/B-ASP/I-ASP/B-OPI/I-OPI`
   - 输出：每条评论的方面词（Aspect）与观点词（Opinion）span

2. 配对分类阶段（Pair）
   - 模型：`AutoModelForSequenceClassification`
   - 输入：评论文本 + 插入 marker 的候选 `(aspect, opinion)` 对
   - 类别空间：`40` 类（`none` + `13 类目 × 3 极性`）
   - 输出：四元组 `(AspectTerms, OpinionTerms, Categories, Polarities)`

### 2.2 候选构造与样本设计

- 候选来源：实体模型预测 span + 训练集词典匹配补召回
- 候选截断：
  - aspect 候选：`[None] + top10`
  - opinion 候选：`top14 + [None]`
- 配对枚举：笛卡尔积 `A × O`
- 训练样本：
  - 正样本：标注中真实四元组
  - 负样本：从候选池采样，默认 `neg_ratio=1.5`
  - 支持 hard negative（可配）

### 2.3 Pair 输入编码

对每个候选对，在原文中插入特殊 marker：

- aspect 左右边界：`[unused1]` / `[unused2]`
- opinion 左右边界：`[unused3]` / `[unused4]`

并拼接提示文本：

- `方面:<aspect_text> 观点:<opinion_text>`

### 2.4 训练目标与推理后处理

- Entity 阶段：token-level 交叉熵
- Pair 阶段：多分类交叉熵（支持 none 类权重、可选关系辅助损失）
- 推理后处理：
  - 分数阈值过滤（`pair_none_threshold`）
  - opinion 级去重（同一 opinion 只保留最高分）
  - 每评论最多保留 `top-k`
  - 无候选命中时回填 `_` 占位行

### 2.5 多模型加权集成

在 `scripts/ensemble_cv.py` 中对多个 checkpoint 做概率加权平均：

`P_ens = (Σ w_i * P_i) / (Σ w_i)`

- 可切换评分规则：`score_max` 或 `score_non_none`
- 支持阈值与 top-k 网格搜索
- 支持去重策略开关

### 2.6 算法流程图

```mermaid
flowchart LR
  A["评论文本"] --> B["阶段1: 实体抽取(BIO)"]
  B --> C["span集合(Aspect/Opinion)"]
  A --> D["词典匹配补召回"]
  C --> E["候选融合与去重"]
  D --> E
  E --> F["枚举A×O(含None)"]
  F --> G["插入marker + prompt编码"]
  G --> H["阶段2: Pair分类(40类)"]
  H --> I["多模型概率加权平均"]
  I --> J["阈值过滤 + opinion去重 + top-k"]
  J --> K["四元组输出CSV"]
```

## 3. 当前可复现的最佳离线结果

- Fold：`fold0`
- F1：`0.7824784724822164`
- Precision：`0.7700810611643331`
- Recall：`0.7952815829528158`
- 模型组合：`macbert_s42 + fold0`
- 集成权重：`1.0 : 0.6`
- 推理参数：
  - `pair_none_threshold = 0.74`
  - `keep_topk_per_review = 6`
  - `score_key = score_max`
  - 启用 opinion 去重

对应文件：`reports/ensemble_best_fold0_metrics.json`

## 4. 线上榜单结果

- 提交文件：`submissions/submit_ensemble_m2w106_fold0param_20260316.csv`
- 线上 F1：`0.764064171123`

详细记录见 `reports/online_result_20260318.md`。

## 5. 仓库内容

- 用于 CV/离线评估与测试集推理的集成脚本
- 本轮使用的种子配置（`macbert_seed3407.yaml`）
- 各项尝试的优化日志
- 最优离线指标快照
- 最优离线预测快照（`outputs/oof/ensemble_best_fold0_pred.csv`）
- 本实验对应的最终提交文件

## 6. 快速复现说明

先安装依赖：

```bash
pip install -r requirements.txt
```

执行 fold0 离线集成评估（验证模式）：

```bash
python scripts/ensemble_cv.py \
  --config configs/macbert_seed3407.yaml \
  --mode val \
  --fold 0 \
  --model-prefixes macbert_s42,fold0 \
  --weights 1.0,0.6 \
  --tune-threshold \
  --th-grid 0.70,0.72,0.74,0.76 \
  --topk-grid 5,6,7 \
  --score-key score_max \
  --save-pred outputs/oof/ensemble_best_fold0_pred.csv \
  --save-report reports/ensemble_best_fold0_metrics.json
```

使用固定参数执行测试集推理：

```bash
python scripts/ensemble_cv.py \
  --config configs/macbert_seed3407.yaml \
  --mode test \
  --model-prefixes macbert_s42,fold0 \
  --weights 1.0,0.6 \
  --pair-none-threshold 0.74 \
  --keep-topk-per-review 6 \
  --score-key score_max \
  --save-pred submissions/submit_ensemble_m2w106_fold0param_20260316.csv \
  --save-report reports/ensemble_submit_metrics.json
```

## 7. 结论

在当前“本地 8GB + 非 LLM + 现有 pipeline”约束下，本路线阶段性停留在离线 `0.78x`、线上 `0.764`。
该仓库用于完整沉淀这一阶段的可复现结果，便于后续继续扩展（更强 backbone、云端高显存训练、多 fold OOF 集成等）。
