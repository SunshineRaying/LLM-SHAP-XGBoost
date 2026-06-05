import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from llm_client import DeepSeekClient


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "xgb_diabetes_model.pkl"
X_TEST_PATH = BASE_DIR / "data" / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "data" / "y_test.csv"
GLOBAL_SHAP_PATH = BASE_DIR / "outputs" / "global_shap_summary.csv"
CONFIG_PATH = BASE_DIR / "outputs" / "config.json"
FEATURE_DESC_PATH = BASE_DIR / "outputs" / "feature_descriptions.json"


def to_builtin_type(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def build_report_input(
    sample_X,
    sample_y,
    sample_prob,
    sample_pred,
    threshold,
    global_shap_summary,
    local_shap_df,
    feature_descriptions
):
    global_explanation_data = []
    for _, row in global_shap_summary.head(10).iterrows():
        feature = row["Feature"]
        global_explanation_data.append({
            "feature": feature,
            "description": feature_descriptions.get(feature, "暂无特征解释"),
            "mean_abs_shap": to_builtin_type(row["MeanAbsSHAP"]),
            "feature_shap_correlation": to_builtin_type(row["Correlation_Feature_SHAP"]),
            "direction": row["Direction"]
        })

    local_explanation_data = []
    for _, row in local_shap_df.head(10).iterrows():
        shap_value = row["SHAPValue"]
        if shap_value > 0:
            effect = "推动模型预测为糖尿病/糖尿病前期高风险"
        elif shap_value < 0:
            effect = "降低模型预测为糖尿病/糖尿病前期高风险的倾向"
        else:
            effect = "对模型预测影响较小"

        feature = row["Feature"]
        local_explanation_data.append({
            "feature": feature,
            "description": feature_descriptions.get(feature, "暂无特征解释"),
            "feature_value": to_builtin_type(row["FeatureValue"]),
            "shap_value": to_builtin_type(row["SHAPValue"]),
            "effect": effect
        })

    return {
        "task": "预测个体是否存在糖尿病或糖尿病前期风险",
        "model": "XGBoost binary classifier",
        "decision_threshold": threshold,
        "prediction_probability": to_builtin_type(sample_prob),
        "predicted_label": int(sample_pred),
        "true_label": int(sample_y),
        "label_definition": {
            "0": "无糖尿病/糖尿病前期",
            "1": "有糖尿病或糖尿病前期"
        },
        "sample_features": sample_X.iloc[0].to_dict(),
        "global_model_behavior": global_explanation_data,
        "local_sample_explanation": local_explanation_data,
        "important_notes": [
            "SHAP 值解释的是模型预测逻辑，不代表真实医学因果关系。",
            "本报告不能替代医生诊断。",
            "如果预测标签与真实标签不一致，应作为误判或需人工复核的样本进一步分析。"
        ]
    }


def generate_report(report_input):
    system_prompt = (
        "你是机器学习可解释性与医学数据分析助手。"
        "请只基于用户提供的 SHAP JSON 生成中文解释报告，"
        "区分模型预测逻辑和医学因果关系，并提醒报告不能替代诊断。"
    )
    user_prompt = (
        "请根据以下 SHAP 结构化数据生成包含预测结论、整体行为、局部推动因素、"
        "局部降低因素、误判分析、偏差局限和总结的中文报告。\n\n"
        f"{json.dumps(report_input, ensure_ascii=False, indent=2)}"
    )
    return DeepSeekClient().generate(system_prompt, user_prompt, temperature=0.2, max_tokens=2200)


def main():
    parser = argparse.ArgumentParser(description="Generate one sample LLM-SHAP report.")
    parser.add_argument("--sample-index", type=int, default=0, help="Index in data/X_test.csv")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs")
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).iloc[:, 0]
    global_shap_summary = pd.read_csv(GLOBAL_SHAP_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(FEATURE_DESC_PATH, "r", encoding="utf-8") as f:
        feature_descriptions = json.load(f)

    if args.sample_index < 0 or args.sample_index >= len(X_test):
        raise ValueError(f"sample-index must be between 0 and {len(X_test) - 1}")

    threshold = float(config.get("best_threshold", 0.65))
    sample_X = X_test.iloc[[args.sample_index]]
    sample_y = int(y_test.iloc[args.sample_index])
    sample_prob = float(model.predict_proba(sample_X)[:, 1][0])
    sample_pred = int(sample_prob >= threshold)

    explainer = shap.TreeExplainer(model)
    sample_shap_values = explainer(sample_X)
    local_shap_df = pd.DataFrame({
        "Feature": sample_X.columns,
        "FeatureValue": sample_X.iloc[0].values,
        "SHAPValue": sample_shap_values.values[0]
    })
    local_shap_df["AbsSHAP"] = local_shap_df["SHAPValue"].abs()
    local_shap_df = local_shap_df.sort_values("AbsSHAP", ascending=False).reset_index(drop=True)

    report_input = build_report_input(
        sample_X=sample_X,
        sample_y=sample_y,
        sample_prob=sample_prob,
        sample_pred=sample_pred,
        threshold=threshold,
        global_shap_summary=global_shap_summary,
        local_shap_df=local_shap_df,
        feature_descriptions=feature_descriptions
    )
    report = generate_report(report_input)

    args.output_dir.mkdir(exist_ok=True)
    json_path = args.output_dir / f"sample_{args.sample_index}_shap_input.json"
    report_path = args.output_dir / f"sample_{args.sample_index}_deepseek_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_input, f, ensure_ascii=False, indent=2)
    report_path.write_text(report, encoding="utf-8")

    print(f"Saved SHAP JSON: {json_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
