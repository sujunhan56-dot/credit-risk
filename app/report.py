"""Explainable risk report: LLM if a key is configured, template otherwise.

Env vars (OpenAI-compatible, same convention as the RAG project):
  LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
Without a key the template report is used - it is built only from the
scorecard contributions, so every sentence traces to a model number.
The LLM is instructed to explain, never to change the decision.
"""
from __future__ import annotations

import os

import httpx

# Chinese display names for report text; unknown features fall back
# to their raw column name.
FEATURE_CN = {
    "checking_status": "支票账户状态", "duration": "贷款期限(月)",
    "credit_history": "信用历史", "purpose": "贷款用途",
    "credit_amount": "贷款金额", "savings_status": "储蓄账户",
    "employment": "就业年限", "installment_commitment": "分期负担率",
    "personal_status": "个人状态", "other_parties": "共同申请人/担保",
    "residence_since": "现住址年限", "property_magnitude": "资产情况",
    "age": "年龄", "other_payment_plans": "其他分期计划",
    "housing": "住房情况", "existing_credits": "已有贷款数",
    "job": "职业类型", "num_dependents": "抚养人数",
    "own_telephone": "是否有电话", "foreign_worker": "外籍劳工",
}


def template_report(pred: dict) -> str:
    """Build the Chinese risk report purely from a prediction dict.

    Lists the top-3 point deductions and top-3 point gains from
    ``pred['contributions']`` (already sorted riskiest-first), so
    every number in the text comes from the scorecard itself.
    Also used as the factual input handed to the LLM path.
    """
    risky = [c for c in pred["contributions"] if c["points"] < 0][:3]
    safe = [c for c in reversed(pred["contributions"]) if c["points"] > 0][:3]
    lines = [
        f"信用评分 {pred['score']} 分，预测违约概率 {pred['prob_default']:.1%}，"
        f"风险等级 {pred['risk_level']}，模型建议："
        f"{'拒绝' if pred['decision'] == 'reject' else '通过'}。",
    ]
    if risky:
        lines.append("主要风险因素：" + "；".join(
            f"{FEATURE_CN.get(c['feature'], c['feature'])}={c['value']}"
            f"（扣 {abs(c['points']):.1f} 分）" for c in risky) + "。")
    if safe:
        lines.append("主要加分因素：" + "；".join(
            f"{FEATURE_CN.get(c['feature'], c['feature'])}={c['value']}"
            f"（加 {c['points']:.1f} 分）" for c in safe) + "。")
    lines.append("说明：评分卡为逻辑回归+WOE分箱，每项分数可追溯到对应分箱的"
                 "历史坏账率；最终授信仍需人工复核。")
    return "\n".join(lines)


def llm_report(pred: dict) -> tuple[str, str]:
    """Return (report, generator) where generator is 'llm' or 'template'."""
    key = os.getenv("LLM_API_KEY")
    if not key:
        return template_report(pred), "template"
    base = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "kimi-k3.1-pro")
    facts = template_report(pred)
    try:
        r = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "temperature": 0.2, "messages": [
                {"role": "system", "content":
                 "你是银行风控报告助手。只能根据给定的评分卡事实写一段简洁的"
                 "中文风险说明，不得改变结论，不得编造数字。"},
                {"role": "user", "content": f"评分卡事实：\n{facts}"},
            ]},
            timeout=30,
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"].strip()
        return (text, "llm") if text else (facts, "template")
    except Exception:
        return facts, "template"
