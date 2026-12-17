# 模型漂移监控报告（PSI）

- 分数 PSI（训练 vs 测试）: **0.0284**（stable，<0.1 稳定 / 0.1-0.25 观察 / >0.25 告警）
- 平均违约概率 训练 0.3 → 测试 0.2964

## 特征 PSI（CSI）

| 特征 | PSI | 等级 |
|---|---|---|
| age | 0.0641 | stable |
| credit_amount | 0.038 | stable |
| purpose | 0.0364 | stable |
| employment | 0.0331 | stable |
| savings_status | 0.0315 | stable |
| credit_history | 0.0183 | stable |
| job | 0.0162 | stable |
| other_payment_plans | 0.0161 | stable |
| duration | 0.0123 | stable |
| installment_commitment | 0.0118 | stable |
| property_magnitude | 0.003 | stable |
| housing | 0.001 | stable |
| checking_status | 0.0 | stable |

## 模拟漂移场景（静态数据无时间轴，场景为模拟）

- **A_downturn_simulated**: 25% of applicants shifted to overdrawn checking, duration x1.3；分数 PSI 0.1236，平均违约概率 0.3569
- **B_channel_mix_simulated**: age -8 years, credit_amount x1.6；分数 PSI 0.0676，平均违约概率 0.3257

处置策略: PSI<0.1 no action; 0.1-0.25 investigate feature/channel mix; >0.25 freeze auto-approval, review/recalibrate or retrain
