# 信贷违约预测 + 大模型可解释报告

银行风控经典路线：**WOE 分箱 → IV 筛变量 → 逻辑回归评分卡 → 分数化 → 可解释报告**。
全程可追溯：每个分数都能拆回某个特征某个分箱的历史坏账率，这正是银行不用黑盒模型的原因。

## 数据（真实公开数据）

- UCI German Credit，经 OpenML `credit-g` 下载，缓存于 `data/german_credit.csv`
- 1000 名申请人，20 个特征，好/坏 = 700/300（坏账率 30%）
- 分层划分训练 700 / 测试 300（`random_state=42`），WOE 分箱与 IV 只在训练集上拟合，防数据泄漏
- 下载失败时才用合成数据兜底，且会在 `source` 字段明确标注 SYNTHETIC（本次为真实数据）

## 架构

```
data/german_credit.csv
  └─ app/woe.py      手写 WOE 分箱 / IV / KS / PSI / 评分卡刻度（无现成库）
       数值特征：训练集分位数分箱(≤5箱)；类别特征：逐类分箱，小箱(<5%)合并
       WOE = ln(P(箱|好)/P(箱|坏))，Laplace 平滑防 ln(0)
       IV  = Σ (P(箱|好)-P(箱|坏))·WOE
  └─ app/model.py    IV≥0.02 筛变量 → 逻辑回归 → 评分卡分数
       刻度：好坏比 50:1 → 600 分，每翻一倍 odds 加 20 分（PDO=20）
       每特征每分箱有独立分值，Σ分值+基础分 = 总分（测试断言）
       产物 artifacts/model.json（纯 JSON，无 pickle，可审计）
  └─ app/report.py   可解释报告：有 LLM_API_KEY 走大模型润色（只许解释不许改结论），
                     无 key 走模板兜底，句子全部来自评分卡贡献项
  └─ app/advanced.py challenger 对比(XGBoost/LightGBM) / SHAP / 成本阈值 / PSI 漂移
                     产物 artifacts/advanced.json + artifacts/drift_report.md
  └─ app/main.py     FastAPI：/health /model/info /metrics /predict /report
                     /compare /thresholds /monitoring
train.py             训练评分卡+challenger 并打印真实指标
tests/               12 个测试（WOE/KS/PDO/分值求和/API/SHAP可加性/成本/漂移）
Dockerfile / docker-compose.yml  容器部署（python:3.12-slim，非 root，健康检查）
```

合规处理：`foreign_worker`（国籍）、`personal_status`（含性别/婚姻）即使 IV 过线也剔除——
银行风控不能用敏感属性做授信依据。

## 真实指标（2026-12-17 实测，seed=42）

| 指标 | 训练集 (n=700) | 测试集 (n=300) |
|---|---|---|
| AUC | 0.8187 | **0.7919** |
| Gini | 0.6374 | 0.5838 |
| KS | 0.5129 | **0.4730** |
| Accuracy@0.5 | 0.7614 | 0.7800 |
| Precision@0.5 | 0.6352 | 0.6935 |
| Recall@0.5 | 0.4810 | 0.4778 |
| 混淆矩阵@0.5 | [[432,58],[109,101]] | [[191,19],[47,43]] |

PSI（训练 vs 测试分数分布）= 0.0284，分布稳定（<0.1 为稳定）。

IV 排名前五：`checking_status` 支票账户状态 0.630、`credit_history` 信用历史 0.252、
`savings_status` 储蓄 0.221、`duration` 期限 0.200、`property_magnitude` 资产 0.139。
最终入模 13 个特征；`num_dependents` 等 5 个 IV<0.02 被筛掉。

示例（模板报告实测）：支票账户透支+48期+金额12000+24岁 → 违约概率 48.1%，
评分 489 分，风险 medium；无支票账户+6期+小额+高储蓄 → 违约概率 2.0%，评分 599 分。

## Challenger 对比：评分卡 vs XGBoost / LightGBM（同划分、同 13 特征）

challenger 用原始特征（数值原样 + 类别 one-hot，训练集拟合），评分卡用 WOE。
超参：300 棵树、深度 3、学习率 0.05、subsample/colsample 0.9（小数据防过拟合）。

| 模型 | 训练 AUC | 测试 AUC | 测试 KS | 测试 Brier | 测试 LogLoss | 5折CV AUC |
|---|---|---|---|---|---|---|
| **评分卡 LR+WOE** | 0.8187 | **0.7919** | 0.4730 | **0.1622** | **0.4928** | **0.7815±0.0232** |
| XGBoost | 0.9721 | 0.7756 | 0.4762 | 0.1736 | 0.5212 | 0.7811±0.0196 |
| LightGBM | 0.9558 | 0.7656 | 0.4619 | 0.1760 | 0.5270 | 0.7792±0.0147 |

结论（别吹，如实说）：1000 条小数据上 GBDT 训练 AUC 0.96+ 明显过拟合，
测试和 CV 都没有赢过评分卡——这正是小样本+强特征工程场景下
「简单模型+WOE」不输黑盒的实证，也是银行敢用评分卡的底气。
数据量上到十万级（Give Me Some Credit）结论大概率反转。

## SHAP 解释（XGBoost，TreeExplainer 精确值）

全局重要性 mean|SHAP|（one-hot 列先按原特征求和再取绝对均值，
避免多类别特征被虚高）：checking_status 0.483、savings_status 0.462、
credit_amount 0.436、age 0.336、duration 0.317——与 IV 排名大体一致，
互相印证。局部解释做了可加性校验：base(-0.845) + ΣSHAP = 模型 margin(1.017)，
测试断言误差 <1e-3。评分卡不需要 SHAP：每箱分值本身就是精确的加性分解。

## 阈值与成本敏感分析（误放 FN : 误拒 FP）

German Credit 官方成本矩阵 FN:FP=5:1。阈值在**训练集**上按成本选，
测试集只算账（防阈值泄漏）。评分卡结果：

| FN:FP | 训练集选定阈值 | 测试通过率 | 通过人群坏账率 | 坏客户召回 | 测试人均成本 | 同口径@0.5 |
|---|---|---|---|---|---|---|
| 1:1 | 0.44 | 74.7% | 19.6% | 51.1% | 0.247 | 0.220 |
| 3:1 | 0.25 | 51.3% | 11.7% | 80.0% | 0.427 | 0.533 |
| **5:1** | **0.17** | **40.3%** | **10.7%** | **85.6%** | **0.557** | **0.847** |
| 10:1 | 0.16 | 38.3% | 8.7% | 88.9% | 0.683 | 1.630 |

读法：成本比越高阈值越低、拒得越多。5:1 时用 0.17 阈值人均成本
比默认 0.5 低 34%（0.557 vs 0.847），代价是通过率从 79% 降到 40%——
真实业务要在成本和规模之间权衡，不存在免费午餐。
参考点：Youden J 阈值 0.250、最大 F1 阈值 0.25（均训练集选定），
5:1 口径测试人均成本均为 0.547。XGBoost 5:1 阈值 0.27，测试人均成本 0.643，
同样不敌评分卡。

## PSI 监控与漂移报告

分数 PSI（训练 vs 测试）= 0.0284（stable）；13 个特征 PSI 全部 <0.1，
最高 age 0.064。完整表见 `artifacts/drift_report.md`，接口 `/monitoring`。
静态数据没有时间轴，另做两个**模拟**漂移场景验证监控逻辑：
A 经济下行（25% 申请人支票账户变透支、期限×1.3）→ 分数 PSI 0.124 进入
watch 区、平均违约概率 0.30→0.357；B 渠道结构变化（年龄-8、金额×1.6）
→ PSI 0.068 仍 stable。处置策略：<0.1 不动，0.1-0.25 查特征/渠道结构，
>0.25 冻结自动审批、复核校准或重训。

## 运行

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py                 # 评分卡+challenger+SHAP+阈值+漂移
.venv/bin/python -m pytest tests/ -q      # 12 passed
.venv/bin/uvicorn app.main:app --port 8001
curl localhost:8001/compare               # 模型对比+SHAP
curl localhost:8001/thresholds            # 成本阈值分析
curl localhost:8001/monitoring            # PSI 漂移报告
# Docker（本机无 Docker 环境，构建未实测；文件按标准写法）
docker compose up --build                 # http://localhost:8001/health
curl -X POST localhost:8001/report -H 'Content-Type: application/json' \
  -d '{"checking_status":"<0","duration":48,"credit_amount":12000,"age":24}'
# 可选大模型报告：export LLM_API_KEY=... LLM_BASE_URL=https://api.moonshot.cn/v1 LLM_MODEL=kimi-k3.1-pro
```

## 局限 / 下一步

- 1000 条 1990 年代德国数据，只证明方法链路，不代表真实业务效果
- 未做分箱单调性约束（可用等距/卡方分箱 + 单调合并改进）
- 未做概率校准（Platt/Isotonic）和拒绝推断（reject inference）
- 下一步：换 Give Me Some Credit（15 万条）验证规模下 GBDT 是否反超、
  概率校准对比、拒绝推断；Docker 文件已备但本机无 Docker 未实测构建
