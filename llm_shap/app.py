import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

from llm_client import DeepSeekClient


# =========================
# 页面基本设置
# =========================
st.set_page_config(
    page_title="LLM-SHAP 糖尿病风险解释系统",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 基于 SHAP 与 DeepSeek 的糖尿病风险可解释性报告生成系统")

st.markdown(
    """
本系统基于 CDC Diabetes Health Indicators 表格数据集，使用 XGBoost 模型进行糖尿病/糖尿病前期风险预测，
并结合 SHAP 与 DeepSeek 生成结构化中文解释报告。

**注意：本系统解释的是机器学习模型的预测逻辑，不构成医学诊断。**
"""
)


# =========================
# 路径配置
# =========================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "xgb_diabetes_model.pkl"
X_TEST_PATH = BASE_DIR / "data" / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "data" / "y_test.csv"
GLOBAL_SHAP_PATH = BASE_DIR / "outputs" / "global_shap_summary.csv"
CONFIG_PATH = BASE_DIR / "outputs" / "config.json"
FEATURE_DESC_PATH = BASE_DIR / "outputs" / "feature_descriptions.json"


# =========================
# 缓存加载函数
# =========================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).iloc[:, 0]
    global_shap_summary = pd.read_csv(GLOBAL_SHAP_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(FEATURE_DESC_PATH, "r", encoding="utf-8") as f:
        feature_descriptions = json.load(f)

    return X_test, y_test, global_shap_summary, config, feature_descriptions


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


# =========================
# 工具函数
# =========================
def to_builtin_type(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    else:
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
    global_top_features = global_shap_summary.head(10).copy()
    global_explanation_data = []

    for _, row in global_top_features.iterrows():
        feature = row["Feature"]
        global_explanation_data.append({
            "feature": feature,
            "description": feature_descriptions.get(feature, "暂无特征解释"),
            "mean_abs_shap": to_builtin_type(row["MeanAbsSHAP"]),
            "feature_shap_correlation": to_builtin_type(row["Correlation_Feature_SHAP"]),
            "direction": row["Direction"]
        })

    local_top_features = local_shap_df.head(10).copy()
    local_explanation_data = []

    for _, row in local_top_features.iterrows():
        feature = row["Feature"]
        shap_value = row["SHAPValue"]

        if shap_value > 0:
            effect = "推动模型预测为糖尿病/糖尿病前期高风险"
        elif shap_value < 0:
            effect = "降低模型预测为糖尿病/糖尿病前期高风险的倾向"
        else:
            effect = "对模型预测影响较小"

        local_explanation_data.append({
            "feature": feature,
            "description": feature_descriptions.get(feature, "暂无特征解释"),
            "feature_value": to_builtin_type(row["FeatureValue"]),
            "shap_value": to_builtin_type(row["SHAPValue"]),
            "effect": effect
        })

    report_input = {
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
            "部分变量方向可能受到数据分布、混杂因素、变量编码和类别不平衡影响。",
            "如果预测标签与真实标签不一致，应作为模型误判或需进一步人工复核的样本进行分析。"
        ]
    }

    return report_input


def generate_deepseek_report(report_input):
    client = DeepSeekClient()

    system_prompt = """
你是一个机器学习可解释性与医学数据分析助手。
你的任务是根据给定的 SHAP 结构化结果，生成中文解释报告。

必须遵守以下规则：
1. 只能基于用户提供的 JSON 信息解释，不得编造不存在的特征、数值或结论。
2. 必须区分“模型预测逻辑”和“真实医学因果关系”。
3. 不允许说某个因素必然导致糖尿病，只能说它在该模型中提高或降低预测风险。
4. 报告不能替代临床诊断，必须提醒需要医生或专业人员进一步评估。
5. 如果 predicted_label 与 true_label 不一致，必须指出这是一个误判样本或需人工复核样本。
6. 语言要清晰，面向非技术用户，但保留必要的机器学习术语。
7. 直接输出报告正文，不要出现“好的”“以下是”“根据您提供”等聊天式开场。
8. 不要使用省略号，不要省略关键分析内容。
"""

    user_prompt = f"""
请根据以下 SHAP 分析结果，生成一份结构化中文解释报告。

报告必须包含以下部分：
1. 模型预测结论
2. 模型整体行为概述
3. 当前样本的主要风险推动因素
4. 当前样本的主要风险降低因素
5. 异常预测或误判分析
6. 潜在偏差与局限性
7. 面向用户的简明总结

SHAP 结构化数据如下：
{json.dumps(report_input, ensure_ascii=False, indent=2)}
"""

    return client.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
        max_tokens=2200
    )


# =========================
# 加载模型与数据
# =========================
model = load_model()
X_test, y_test, global_shap_summary, config, feature_descriptions = load_data()
explainer = load_explainer(model)

threshold = float(config.get("best_threshold", 0.65))


# =========================
# 侧边栏：样本选择
# =========================
st.sidebar.header("样本选择")

sample_idx = st.sidebar.number_input(
    "请输入测试集样本编号",
    min_value=0,
    max_value=len(X_test) - 1,
    value=0,
    step=1
)

sample_X = X_test.iloc[[sample_idx]]
sample_y = int(y_test.iloc[sample_idx])

sample_prob = float(model.predict_proba(sample_X)[:, 1][0])
sample_pred = int(sample_prob >= threshold)

st.sidebar.markdown("---")
st.sidebar.write("当前阈值：", threshold)
st.sidebar.write("预测概率：", round(sample_prob, 4))
st.sidebar.write("预测标签：", sample_pred)
st.sidebar.write("真实标签：", sample_y)


# =========================
# 顶部预测结果
# =========================
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("预测概率", f"{sample_prob:.3f}")

with col2:
    st.metric("分类阈值", f"{threshold:.2f}")

with col3:
    st.metric("预测标签", "高风险" if sample_pred == 1 else "低风险")

with col4:
    st.metric("真实标签", "阳性" if sample_y == 1 else "阴性")


if sample_pred != sample_y:
    st.warning("当前样本预测标签与真实标签不一致，属于潜在误判样本，建议进行人工复核。")
else:
    st.success("当前样本预测标签与真实标签一致。")


# =========================
# 显示样本特征
# =========================
st.subheader("一、当前样本特征")
st.dataframe(sample_X, use_container_width=True)


# =========================
# 全局 SHAP 解释
# =========================
st.subheader("二、模型整体行为：全局 SHAP 特征重要性")

st.markdown(
    """
下表展示了模型在整体测试样本中最依赖的特征。
MeanAbsSHAP 越大，表示该特征对模型预测的平均影响越大。
"""
)

st.dataframe(global_shap_summary.head(15), use_container_width=True)

st.bar_chart(
    global_shap_summary.head(15).set_index("Feature")["MeanAbsSHAP"]
)


# =========================
# 局部 SHAP 解释
# =========================
st.subheader("三、当前样本的局部 SHAP 解释")

sample_shap_values = explainer(sample_X)

local_shap_df = pd.DataFrame({
    "Feature": sample_X.columns,
    "FeatureValue": sample_X.iloc[0].values,
    "SHAPValue": sample_shap_values.values[0]
})

local_shap_df["AbsSHAP"] = local_shap_df["SHAPValue"].abs()
local_shap_df = local_shap_df.sort_values(
    by="AbsSHAP",
    ascending=False
).reset_index(drop=True)

st.dataframe(local_shap_df.head(15), use_container_width=True)

st.markdown("#### Waterfall 图：单样本预测贡献分解")

fig = plt.figure()
shap.plots.waterfall(sample_shap_values[0], max_display=12, show=False)
st.pyplot(fig, clear_figure=True)


# =========================
# 生成 DeepSeek 报告
# =========================
st.subheader("四、DeepSeek 生成的自然语言解释报告")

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

with st.expander("查看输入给 DeepSeek 的结构化 SHAP JSON"):
    st.json(report_input)

if st.button("生成 DeepSeek 解释报告"):
    with st.spinner("DeepSeek 正在生成解释报告，请稍候..."):
        try:
            report = generate_deepseek_report(report_input)
            st.markdown(report)

            output_dir = BASE_DIR / "outputs"
            output_dir.mkdir(exist_ok=True)

            report_path = output_dir / f"streamlit_sample_{sample_idx}_report.md"
            json_path = output_dir / f"streamlit_sample_{sample_idx}_input.json"

            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report)

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report_input, f, ensure_ascii=False, indent=2)

            st.success(f"报告已保存到：{report_path}")

        except Exception as e:
            st.error("DeepSeek 报告生成失败。")
            st.exception(e)
else:
    st.info("点击上方按钮后，系统会调用 DeepSeek，根据 SHAP 结构化结果生成中文解释报告。")