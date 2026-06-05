import os
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)


class DeepSeekClient:
    def __init__(self):
        api_key = os.getenv("DEEPSEEK_API_KEY")
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        use_mock = os.getenv("DEEPSEEK_USE_MOCK", "").lower() in {"1", "true", "yes"}

        self.model = model
        self.client = None

        if api_key and not use_mock:
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url
            )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2200
    ) -> str:
        if self.client is None:
            return self._generate_mock_report(user_prompt)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )

        return response.choices[0].message.content

    def _generate_mock_report(self, user_prompt: str) -> str:
        """Generate a deterministic local report when no API key is configured."""
        report_input = self._extract_json(user_prompt)
        if not report_input:
            return (
                "## 本地示例解释报告\n\n"
                "当前未配置 DEEPSEEK_API_KEY，系统返回本地 mock 报告。"
                "请在 .env 中配置 API Key 后重新运行，以获得真实 LLM 生成结果。"
            )

        pred = report_input.get("predicted_label")
        truth = report_input.get("true_label")
        prob = float(report_input.get("prediction_probability", 0.0))
        threshold = float(report_input.get("decision_threshold", 0.5))
        label_text = "高风险" if pred == 1 else "低风险"
        truth_text = "阳性" if truth == 1 else "阴性"

        global_features = report_input.get("global_model_behavior", [])[:5]
        local_features = report_input.get("local_sample_explanation", [])
        risk_up = [row for row in local_features if row.get("shap_value", 0) > 0][:5]
        risk_down = [row for row in local_features if row.get("shap_value", 0) < 0][:5]

        def format_feature_rows(rows):
            if not rows:
                return "- 暂无显著特征。"
            lines = []
            for row in rows:
                feature = row.get("feature", "未知特征")
                value = row.get("feature_value", "")
                shap_value = float(row.get("shap_value", 0.0))
                desc = row.get("description", "暂无特征解释")
                effect = row.get("effect", "")
                lines.append(
                    f"- {feature}={value}，SHAP={shap_value:.4f}。{desc}；{effect}。"
                )
            return "\n".join(lines)

        global_lines = []
        for row in global_features:
            global_lines.append(
                "- {feature}：MeanAbsSHAP={mean_abs_shap:.4f}，{direction}。".format(
                    feature=row.get("feature", "未知特征"),
                    mean_abs_shap=float(row.get("mean_abs_shap", 0.0)),
                    direction=row.get("direction", "方向不明确")
                )
            )

        mismatch = pred != truth
        mismatch_note = (
            "当前样本预测标签与真实标签不一致，应作为误判或需人工复核样本分析。"
            if mismatch else
            "当前样本预测标签与真实标签一致，但仍不能替代专业医学判断。"
        )

        return f"""## 模型预测结论

模型给出的阳性概率为 {prob:.4f}，当前决策阈值为 {threshold:.2f}，因此预测为“{label_text}”。该样本真实标签为“{truth_text}”。{mismatch_note}

## 模型整体行为概述

从全局 SHAP 结果看，模型主要依赖以下特征形成糖尿病或糖尿病前期风险判断：
{chr(10).join(global_lines) if global_lines else "- 暂无全局特征数据。"}

## 当前样本的主要风险推动因素

{format_feature_rows(risk_up)}

## 当前样本的主要风险降低因素

{format_feature_rows(risk_down)}

## 异常预测或误判分析

SHAP 值解释的是模型在当前输入上的预测逻辑，而不是医学因果关系。若预测与真实标签不一致，可能与类别不平衡、特征编码、样本边界模糊或缺少关键临床变量有关，建议结合人工复核和更多临床信息判断。

## 潜在偏差与局限性

本报告由本地 mock 模板生成，仅用于无 API Key 时验证项目流程。模型使用表格调查特征进行预测，可能受到样本分布、社会经济变量、健康自评变量和数据采集偏差影响。报告不能替代医生诊断。

## 面向用户的简明总结

该样本的预测主要由局部 SHAP 值较大的特征共同决定。请把本结果理解为机器学习模型的风险提示和解释示例，而不是确定的医学结论。
"""

    @staticmethod
    def _extract_json(text: str):
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
