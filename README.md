# 信贷违约预测 + 大模型可解释报告

银行风控经典路线：**WOE 分箱 → IV 筛变量 → 逻辑回归评分卡 → 分数化 → 可解释报告**。
全程可追溯：每个分数都能拆回某个特征某个分箱的历史坏账率，这正是银行不用黑盒模型的原因。

## 数据（真实公开数据）

- UCI German Credit，经 OpenML `credit-g` 下载，缓存于 `data/german_credit.csv`
- 1000 名申请人，20 个特征，好/坏 = 700/300（坏账率 30%）
- 分层划分训练 700 / 测试 300（`random_state=42`），WOE 分箱与 IV 只在训练集上拟合，防数据泄漏
- 下载失败时才用合成数据兜底，且会在 `source` 字段明确标注 SYNTHETIC（本次为真实数据）

## 架构

```mermaid
flowchart TD
    CSV["data/german_credit.csv<br/>UCI German Credit，1000 条"] --> DATA["app/data.py<br/>加载 / 缓存 / 合成兜底标注"]
    DATA --> WOE["app/woe.py<br/>WOE 分箱 · IV · KS · PSI · PDO 刻度"]
    WOE --> MODEL["app/model.py<br/>IV 筛变量 + 逻辑回归评分卡"]
    MODEL --> MJ["artifacts/model.json<br/>纯 JSON 模型产物"]
    DATA --> ADV["app/advanced.py<br/>XGBoost / LightGBM 对比 · SHAP<br/>成本阈值 · PSI 漂移"]
    ADV --> AJ["artifacts/advanced.json<br/>+ drift_report.md"]
    MJ --> API["app/main.py<br/>FastAPI 服务"]
    AJ --> API
    API --> PRED["POST /predict<br/>概率 / 分数 / 逐特征贡献"]
    API --> REP["app/report.py<br/>POST /report 可解释报告<br/>模板兜底 / 可选 LLM 润色"]
    TRAIN["train.py<br/>训练入口"] --> MODEL
    TRAIN --> ADV
    TESTS["tests/<br/>26 个测试"] -.->|校验| WOE
    TESTS -.->|校验| API
```

模块明细：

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
  └─ app/main.py     FastAPI：/health /model/info /metrics /predict /predict/batch /report
                     /compare /thresholds /monitoring
train.py             训练评分卡+challenger 并打印真实指标
tests/               26 个测试（WOE/KS/PDO/分值求和/API/SHAP可加性/成本/漂移/
                     PSI性质/阈值单调性/边界输入/API异常/批量打分/入参校验）
Dockerfile / docker-compose.yml  容器部署（python:3.12-slim，非 root，健康检查）
```

合规处理：`foreign_worker`（国籍）、`personal_status`（含性别/婚姻）即使 IV 过线也剔除——
银行风控不能用敏感属性做授信依据。

入参校验：API 数值字段带合理范围（期限 1~360 月、金额 >0、年龄 18~120、
`installment_commitment`/`residence_since` 为 1~4 类别码等），无意义数值
（如负期限会落入最短分箱、反而显得更安全）直接返回 422，不静默打分；
范围比训练数据（期限 4~72 月、年龄 19~75）放宽，正常申请人不会被误拒。
缺失字段仍用训练集默认值，未见类别仍取中性 WOE。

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

示例（实测，其余特征取训练集默认值）：支票账户透支+48期+金额12000+24岁 →
违约概率 59.7%，评分 475.8 分，风险 high，建议拒绝；无支票账户+6期+金额1000+
高储蓄（≥1000）→ 违约概率 2.0%，评分 598.8 分，风险 low。完整请求/响应见
下文「运行示例」。

## Challenger 对比：评分卡 vs XGBoost / LightGBM（同划分、同 13 特征）

challenger 用原始特征（数值原样 + 类别 one-hot，训练集拟合），评分卡用 WOE。
超参：300 棵树、深度 3、学习率 0.05、subsample/colsample 0.9（小数据防过拟合）。

| 模型 | 训练 AUC | 测试 AUC | 测试 KS | 测试 Brier | 测试 LogLoss | 5折CV AUC |
|---|---|---|---|---|---|---|
| **评分卡 LR+WOE** | 0.8187 | **0.7919** | 0.4730 | **0.1622** | **0.4928** | **0.7815±0.0232** |
| XGBoost | 0.9721 | 0.7756 | 0.4762 | 0.1736 | 0.5212 | 0.7811±0.0196 |
| LightGBM | 0.9558 | 0.7656 | 0.4619 | 0.1760 | 0.5270 | 0.7792±0.0147 |

结论：1000 条小数据上 GBDT 训练 AUC 0.96+ 明显过拟合，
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

## 快速开始

以下命令在项目根目录执行（Python 3.12）。统一用 `.venv/bin/` 前缀调用
虚拟环境里的解释器和工具，无需先 `activate`；Windows 下把 `.venv/bin/`
换成 `.venv\Scripts\`。

```bash
# 1) 建虚拟环境并安装依赖
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2) 训练：评分卡 + challenger + SHAP + 成本阈值 + PSI 漂移，
#    产物写入 artifacts/，指标打印到终端
.venv/bin/python train.py

# 3) 跑全部测试
.venv/bin/python -m pytest tests/ -q      # 26 passed

# 4) 启动 API 服务（保持运行，另开一个终端执行第 5 步）
.venv/bin/uvicorn app.main:app --port 8001

# 5) 调用 API
curl http://127.0.0.1:8001/health
curl -X POST http://127.0.0.1:8001/predict -H 'Content-Type: application/json' \
  -d '{"checking_status":"<0","duration":48,"credit_amount":12000,"age":24}'
curl -X POST http://127.0.0.1:8001/predict/batch -H 'Content-Type: application/json' \
  -d '{"applicants":[{"checking_status":"<0","duration":48},{"checking_status":"no checking","duration":6}]}'
  # 批量打分（1~1000 条/次，结果与入参同序，附通过率/平均概率/风险分布汇总）
curl -X POST http://127.0.0.1:8001/report -H 'Content-Type: application/json' \
  -d '{"checking_status":"<0","duration":48,"credit_amount":12000,"age":24}'
curl http://127.0.0.1:8001/compare       # 模型对比 + SHAP
curl http://127.0.0.1:8001/thresholds    # 成本阈值分析
curl http://127.0.0.1:8001/monitoring    # PSI 漂移报告
```

可选：大模型润色报告（不配置则自动走模板报告，结论不变）。
把占位符换成自己的 key，不要把真实 key 写进代码或提交到仓库：

```bash
export LLM_API_KEY=<your-api-key>
export LLM_BASE_URL=https://api.moonshot.cn/v1   # OpenAI 兼容接口地址
export LLM_MODEL=kimi-k3.1-pro
.venv/bin/uvicorn app.main:app --port 8001
```

Docker（本机无 Docker 环境，构建未实测；文件按标准写法）：

```bash
docker compose up --build                 # http://127.0.0.1:8001/health
```

## 运行示例

以下为 2026-12-17 在本机实际运行的**示例输出摘录**（终端文本，非截图；
省略处以 `...` 标注，数值与上文指标表一致）。

训练（`train.py`，省略其余特征的 IV 行与 metrics JSON 的展开）：

```text
$ .venv/bin/python train.py
source: UCI German Credit via OpenML credit-g (cached CSV)
selected features (IV>=0.02): ['checking_status', 'credit_history', 'savings_status', 'duration', 'property_magnitude', 'employment', 'purpose', 'other_payment_plans', 'housing', 'age', 'credit_amount', 'installment_commitment', 'job']

IV ranking:
  checking_status          IV=0.6300 bins=4
  credit_history           IV=0.2520 bins=5
  savings_status           IV=0.2213 bins=5
  duration                 IV=0.2003 bins=5
  property_magnitude       IV=0.1386 bins=4
  ...（省略其余 15 个特征与 metrics JSON；测试集 AUC=0.7919、KS=0.4730）

=== challengers (same split/features) ===
scorecard_lr   test AUC=0.7919 KS=0.473 Brier=0.1622 CV5=0.7815+-0.0232
xgboost        test AUC=0.7756 KS=0.4762 Brier=0.1736 CV5=0.7811+-0.0196
lightgbm       test AUC=0.7656 KS=0.4619 Brier=0.176 CV5=0.7792+-0.0147
SHAP top5: [('checking_status', 0.4829), ('savings_status', 0.4618), ('credit_amount', 0.4356), ('age', 0.3358), ('duration', 0.3165)]
cost 5:1 threshold(train-chosen)=0.17 test cost/applicant=0.5567 vs @0.5 0.8467
score PSI: 0.0284 stable
```

API（先按快速开始第 4 步启动服务；`/predict` 响应经
`python -m json.tool` 格式化，贡献项只摘录第一项）：

```text
$ curl http://127.0.0.1:8001/health
{"status":"ok","features":13}

$ curl -X POST http://127.0.0.1:8001/predict -H 'Content-Type: application/json' \
    -d '{"checking_status":"<0","duration":48,"credit_amount":12000,"age":24}'
{
    "prob_default": 0.5972,
    "score": 475.8,
    "decision": "reject",
    "risk_level": "high",
    "contributions": [
        {
            "feature": "checking_status",
            "value": "<0",
            "woe": -0.7589,
            "coef": -0.7527,
            "points": -16.48
        },
        ...（省略其余 12 个特征的贡献项）
    ]
}
```

同一入参调用 `/report`（未配置 LLM key，走模板报告，
`report_generator` 为 `template`），响应中的 `report` 字段：

```text
信用评分 475.8 分，预测违约概率 59.7%，风险等级 high，模型建议：拒绝。
主要风险因素：支票账户状态=<0（扣 16.5 分）；贷款期限(月)=48.0（扣 14.0 分）；年龄=24.0（扣 8.0 分）。
主要加分因素：贷款用途=radio/tv（加 10.0 分）；其他分期计划=none（加 3.6 分）；住房情况=own（加 2.9 分）。
说明：评分卡为逻辑回归+WOE分箱，每项分数可追溯到对应分箱的历史坏账率；最终授信仍需人工复核。
```

## 局限 / 下一步

- 1000 条 1990 年代德国数据，只证明方法链路，不代表真实业务效果
- 未做分箱单调性约束（可用等距/卡方分箱 + 单调合并改进）
- 未做概率校准（Platt/Isotonic）和拒绝推断（reject inference）
- 下一步：换 Give Me Some Credit（15 万条）验证规模下 GBDT 是否反超、
  概率校准对比、拒绝推断；Docker 文件已备但本机无 Docker 未实测构建
