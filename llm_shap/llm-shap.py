from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# =========================================================
# 0. 基础路径配置
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

data_dir = BASE_DIR / "data"
models_dir = BASE_DIR / "models"
outputs_dir = BASE_DIR / "outputs"

data_dir.mkdir(exist_ok=True)
models_dir.mkdir(exist_ok=True)
outputs_dir.mkdir(exist_ok=True)

x_path = data_dir / "cdc_diabetes_X.csv"
y_path = data_dir / "cdc_diabetes_y.csv"

print("=" * 80)
print("开始准备正式版模型与 Streamlit 所需文件")
print("=" * 80)


# =========================================================
# 1. 读取本地完整数据
# =========================================================
if not x_path.exists() or not y_path.exists():
    raise FileNotFoundError(
        "未找到本地数据文件。请确认 data 文件夹下存在 "
        "cdc_diabetes_X.csv 和 cdc_diabetes_y.csv。"
    )

X = pd.read_csv(x_path)
y = pd.read_csv(y_path)

if isinstance(y, pd.DataFrame):
    y = y.iloc[:, 0]

print("\n[1] 数据读取完成")
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\n完整标签分布:")
print(y.value_counts())

print("\n完整标签比例:")
print(y.value_counts(normalize=True))


# =========================================================
# 2. 使用全部数据进行训练/测试集划分
# =========================================================
X_use = X.copy()
y_use = y.copy()

X_train, X_test, y_train, y_test = train_test_split(
    X_use,
    y_use,
    test_size=0.2,
    random_state=42,
    stratify=y_use
)

print("\n[2] 训练集/测试集划分完成")
print("训练集:", X_train.shape)
print("测试集:", X_test.shape)

print("\n训练集标签分布:")
print(y_train.value_counts())

print("\n测试集标签分布:")
print(y_test.value_counts())


# =========================================================
# 3. 训练 XGBoost 模型
# =========================================================
negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
scale_pos_weight = negative_count / positive_count

print("\n[3] 类别不平衡参数")
print("阴性样本数量:", negative_count)
print("阳性样本数量:", positive_count)
print("scale_pos_weight:", scale_pos_weight)

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    scale_pos_weight=scale_pos_weight,
    random_state=42
)

print("\n[4] 开始训练 XGBoost 模型...")
xgb_model.fit(X_train, y_train)
print("XGBoost 模型训练完成")


# =========================================================
# 4. 默认阈值 0.5 下的模型评估
# =========================================================
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
xgb_pred_05 = (xgb_prob >= 0.5).astype(int)

default_result = {
    "Model": "XGBoost_threshold_0.50",
    "Threshold": 0.5,
    "Accuracy": accuracy_score(y_test, xgb_pred_05),
    "Precision": precision_score(y_test, xgb_pred_05, zero_division=0),
    "Recall": recall_score(y_test, xgb_pred_05),
    "F1": f1_score(y_test, xgb_pred_05),
    "ROC-AUC": roc_auc_score(y_test, xgb_prob)
}

print("\n[5] 默认阈值 0.50 评估结果")
print(pd.DataFrame([default_result]))

print("\n默认阈值分类报告:")
print(classification_report(y_test, xgb_pred_05))

print("默认阈值混淆矩阵:")
print(confusion_matrix(y_test, xgb_pred_05))


# =========================================================
# 5. 阈值扫描，自动选择 F1 最优阈值
# =========================================================
print("\n[6] 开始进行阈值扫描...")

thresholds = np.arange(0.1, 0.91, 0.05)
threshold_results = []

for threshold in thresholds:
    pred = (xgb_prob >= threshold).astype(int)

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, xgb_prob)
    })

threshold_df = pd.DataFrame(threshold_results)

best_f1_row = threshold_df.loc[threshold_df["F1"].idxmax()]
best_threshold = float(best_f1_row["Threshold"])

print("\n阈值扫描结果:")
print(threshold_df)

print("\nF1 最优阈值:")
print(best_f1_row)

xgb_pred_best = (xgb_prob >= best_threshold).astype(int)

best_result = {
    "Model": f"XGBoost_threshold_{best_threshold:.2f}",
    "Threshold": best_threshold,
    "Accuracy": accuracy_score(y_test, xgb_pred_best),
    "Precision": precision_score(y_test, xgb_pred_best, zero_division=0),
    "Recall": recall_score(y_test, xgb_pred_best),
    "F1": f1_score(y_test, xgb_pred_best),
    "ROC-AUC": roc_auc_score(y_test, xgb_prob)
}

print("\n[7] 最优阈值评估结果")
print(pd.DataFrame([best_result]))

print("\n最优阈值分类报告:")
print(classification_report(y_test, xgb_pred_best))

print("最优阈值混淆矩阵:")
print(confusion_matrix(y_test, xgb_pred_best))


# =========================================================
# 6. 计算全局 SHAP 解释
# =========================================================
print("\n[8] 开始计算 SHAP 全局解释...")

# 注意：模型使用全量训练集训练，但 SHAP 解释只抽取部分测试集以降低计算开销
SHAP_SAMPLE_SIZE = min(3000, len(X_test))

X_shap = X_test.sample(
    n=SHAP_SAMPLE_SIZE,
    random_state=42
)

print("用于 SHAP 分析的数据规模:", X_shap.shape)

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_shap)
shap_array = shap_values.values

direction_rows = []

for i, feature in enumerate(X_shap.columns):
    feature_values = X_shap[feature].values
    feature_shap_values = shap_array[:, i]

    corr = np.corrcoef(feature_values, feature_shap_values)[0, 1]

    if np.isnan(corr):
        corr = 0.0

    if corr > 0.1:
        direction = "特征值越高，通常越推动模型预测为糖尿病/糖尿病前期风险"
    elif corr < -0.1:
        direction = "特征值越高，通常越降低模型预测的糖尿病/糖尿病前期风险"
    else:
        direction = "未呈现明确单调方向"

    direction_rows.append({
        "Feature": feature,
        "MeanAbsSHAP": float(np.abs(feature_shap_values).mean()),
        "Correlation_Feature_SHAP": float(corr),
        "Direction": direction
    })

global_shap_summary = pd.DataFrame(direction_rows)

global_shap_summary = global_shap_summary.sort_values(
    by="MeanAbsSHAP",
    ascending=False
).reset_index(drop=True)

print("\n全局 SHAP 计算完成，前 15 个重要特征:")
print(global_shap_summary.head(15))


# =========================================================
# 7. 特征解释字典
# =========================================================
feature_descriptions = {
    "HighBP": "是否有高血压，1 表示有高血压，0 表示无高血压",
    "HighChol": "是否有高胆固醇，1 表示有高胆固醇，0 表示无高胆固醇",
    "CholCheck": "过去 5 年是否检查过胆固醇，1 表示检查过，0 表示未检查",
    "BMI": "体重指数 Body Mass Index",
    "Smoker": "是否一生中至少吸过 100 支烟，1 表示是，0 表示否",
    "Stroke": "是否曾被告知患有卒中，1 表示是，0 表示否",
    "HeartDiseaseorAttack": "是否曾被告知患有冠心病或心肌梗死，1 表示是，0 表示否",
    "PhysActivity": "过去 30 天是否有体育活动，1 表示有，0 表示无",
    "Fruits": "是否每天摄入水果，1 表示是，0 表示否",
    "Veggies": "是否每天摄入蔬菜，1 表示是，0 表示否",
    "HvyAlcoholConsump": "是否重度饮酒，1 表示是，0 表示否",
    "AnyHealthcare": "是否有任何医疗保障，1 表示有，0 表示无",
    "NoDocbcCost": "过去 12 个月是否因费用问题无法看医生，1 表示是，0 表示否",
    "GenHlth": "总体健康自评，1 表示极好，5 表示较差",
    "MentHlth": "过去 30 天中心理健康不佳的天数",
    "PhysHlth": "过去 30 天中身体健康不佳的天数",
    "DiffWalk": "是否行走或爬楼困难，1 表示是，0 表示否",
    "Sex": "性别编码，通常 0 表示女性，1 表示男性",
    "Age": "年龄分组，数值越大表示年龄组越高",
    "Education": "教育水平分组，数值越大表示教育水平越高",
    "Income": "收入水平分组，数值越大表示收入水平越高"
}


# =========================================================
# 8. 保存模型、测试集、评估结果和配置文件
# =========================================================
print("\n[9] 开始保存正式版文件...")

# 8.1 保存模型
model_path = models_dir / "xgb_diabetes_model.pkl"
joblib.dump(xgb_model, model_path)

# 8.2 保存测试集
X_test_reset = X_test.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)

X_test_path = data_dir / "X_test.csv"
y_test_path = data_dir / "y_test.csv"

X_test_reset.to_csv(X_test_path, index=False)
y_test_reset.to_csv(y_test_path, index=False)

# 8.3 保存全局 SHAP 表
global_shap_path = outputs_dir / "global_shap_summary.csv"
global_shap_summary.to_csv(global_shap_path, index=False)

# 8.4 保存阈值扫描结果
threshold_path = outputs_dir / "threshold_results.csv"
threshold_df.to_csv(threshold_path, index=False)

# 8.5 保存模型评估结果
metrics_df = pd.DataFrame([default_result, best_result])
metrics_path = outputs_dir / "model_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

# 8.6 保存分类报告和混淆矩阵
evaluation_summary = {
    "default_threshold": {
        "threshold": 0.5,
        "metrics": default_result,
        "confusion_matrix": confusion_matrix(y_test, xgb_pred_05).tolist(),
        "classification_report": classification_report(
            y_test,
            xgb_pred_05,
            output_dict=True
        )
    },
    "best_threshold": {
        "threshold": best_threshold,
        "metrics": best_result,
        "confusion_matrix": confusion_matrix(y_test, xgb_pred_best).tolist(),
        "classification_report": classification_report(
            y_test,
            xgb_pred_best,
            output_dict=True
        )
    }
}

evaluation_path = outputs_dir / "evaluation_summary.json"
with open(evaluation_path, "w", encoding="utf-8") as f:
    json.dump(evaluation_summary, f, ensure_ascii=False, indent=2)

# 8.7 保存配置文件
config = {
    "best_threshold": best_threshold,
    "model_name": "XGBoost",
    "task": "Diabetes or prediabetes risk prediction",
    "dataset": "CDC Diabetes Health Indicators",
    "full_dataset_size": int(len(X)),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "shap_sample_size": int(SHAP_SAMPLE_SIZE),
    "positive_label": 1,
    "negative_label": 0,
    "note": "模型训练与测试使用完整数据集；SHAP 全局解释从测试集中随机抽取部分样本以降低计算开销。"
}

config_path = outputs_dir / "config.json"
with open(config_path, "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

# 8.8 保存特征解释字典
feature_desc_path = outputs_dir / "feature_descriptions.json"
with open(feature_desc_path, "w", encoding="utf-8") as f:
    json.dump(feature_descriptions, f, ensure_ascii=False, indent=2)


print("\n正式版文件保存完成！")
print("模型文件:", model_path)
print("测试集 X:", X_test_path)
print("测试集 y:", y_test_path)
print("全局 SHAP 表:", global_shap_path)
print("阈值扫描结果:", threshold_path)
print("模型评估结果:", metrics_path)
print("详细评估 JSON:", evaluation_path)
print("配置文件:", config_path)
print("特征解释字典:", feature_desc_path)

print("\n" + "=" * 80)
print("prepare_assets.py 运行完成，可以重新启动 Streamlit。")
print("=" * 80)