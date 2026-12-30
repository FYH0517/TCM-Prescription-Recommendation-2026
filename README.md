# 中医药处方推荐算法竞赛（2026）

本项目是 2026 年中医药处方推荐算法竞赛的个人实验整理。仓库仅保留从基线到最终方案的**几版关键代码、配置、提交结果与报告**，未上传全部实验目录、临时缓存和模型权重。

## 任务与数据

- **任务**：根据患者症状（390 维 multi-hot）从 805 味中药中推荐 Top-5 处方，评价指标为 macro F1@5。
- **数据**：33,765 条处方记录（27,012 训练 / 6,753 测试），附药材/症状元数据及基于 ETCM 的性味归经、主治功效领域特征。
- `data/` 为竞赛 CSV，`features/` 为 BGE 名称向量与领域特征 `.npz` 及构建脚本。

## 关键版本与结果

| 版本 | 主要思路 | 平台 F1@5 | 备注 |
| --- | --- | --- | --- |
| Baseline | 双塔（ID + BGE 名称向量 + ETCM）+ BCE，50 轮 | 0.17427 | 随机划分本地 0.2178 |
| V5 领域增强 | 155 味高频药标签 + listwise focal（γ=4）+ 3 seed | **0.18441** | 平台超过基线 |
| Lookup 记忆 | 训练处方共现记忆检索 | 0.1828 | 强规则基线，泛化有限 |
| 异质集成 | 不同损失/领域增强配置的 logits 融合 | 0.18432 | 错误模式互补 |
| Improve3 | 单塔 + 条件软标签 + 频率校准（3 seed） | 0.23453* | id 段划分本地验证 |
| Improve4 | 上述 + sym-kNN 平滑，3 seed 集成 | 0.23781* | id 段划分本地验证 |
| **Ens Final（最终）** | 6 配置 × 3 seed 单塔集成 + listwise focal + 软标签 + 频率校准 α=0.1 | **0.19019** | 较基线 +0.01592（相对 +9.1%），最终提交 |

\* 随机划分存在同模板泄露，因此后期改用更严格的 id 段划分（训练 `<24310`、验证 `>=24310`）与 tail_match 交叉验证；带 `*` 的结果为本地验证，未在平台实测，不可与平台分直接比较。

## 目录结构

- `baseline.py`、`data.py`、`model.py`、`metrics.py`：基线双塔流程与公共工具。
- `v5_domain.py`、`hetero_ensemble.py`、`build_lookup_submission.py`、`listwise_ensemble.py`、`improve3_final.py`、`improve4_final.py`、`single_final.py`：各关键版本脚本。
- `results/`：7 个关键版本的提交 CSV 与配置/摘要（不含 `.pt` 权重与 `.npy` 缓存）。
- `reports/`：优化过程报告与最终课程设计报告（含完整消融与结论）。

## 快速复现

```bash
pip install -r requirements.txt
python baseline.py --device cpu --output-dir ./my_result
```

其余脚本沿用同一套 `data/`、`features/` 路径约定，具体参数见各脚本头部说明与 `results/*/config.json`。
