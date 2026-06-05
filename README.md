# LLM-SHAP：基于 SHAP 与 LLM 的表格可解释性报告生成

本项目实现了一个面向表格分类任务的可解释性报告生成框架：先使用 XGBoost 训练糖尿病/糖尿病前期风险预测模型，再用 SHAP 计算全局与局部解释，最后将结构化 SHAP 结果交给 LLM 生成中文自然语言报告。项目同时提供 Streamlit 交互界面和命令行样例报告生成脚本。

## 项目结构

```text
.
├── data/
│   ├── cdc_diabetes_X.csv
│   ├── cdc_diabetes_y.csv
│   ├── X_test.csv
│   └── y_test.csv
├── models/
│   └── xgb_diabetes_model.pkl
├── outputs/
│   ├── model_metrics.csv
│   ├── threshold_results.csv
│   ├── global_shap_summary.csv
│   ├── evaluation_summary.json
│   ├── sample_0_shap_input.json
│   ├── sample_0_deepseek_report.md
│   ├── threshold_search.png
│   └── global_shap_top10.png
├── llm-shap.py
├── generate_sample_report.py
├── app.py
├── llm_client.py
└── requirements.txt
```

## 环境准备

推荐 Python 3.10 或 3.11。当前本机已验证可通过 conda 环境 `llmshap` 运行：

```powershell
conda activate llmshap
pip install -r requirements.txt
```

如果从零创建环境：

```powershell
conda create -n llmshap python=3.10 -y
conda activate llmshap
pip install -r requirements.txt
```

## LLM 配置

项目支持 DeepSeek API，也支持无 API Key 的本地 mock 报告，方便 GitHub 复现。

复制 `.env.example` 为 `.env`，按需填写：

```env
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_USE_MOCK=0
```

如果没有 API Key，可以不创建 `.env`，或设置：

```env
DEEPSEEK_USE_MOCK=1
```

mock 模式不会调用外部模型，会基于 SHAP JSON 生成确定性的中文示例报告。

## 复现实验

1. 训练模型、划分测试集、计算 SHAP 并保存结果：

```powershell
python .\llm-shap.py
```

运行后会生成或更新：

- `models/xgb_diabetes_model.pkl`
- `data/X_test.csv`
- `data/y_test.csv`
- `outputs/model_metrics.csv`
- `outputs/threshold_results.csv`
- `outputs/global_shap_summary.csv`
- `outputs/evaluation_summary.json`
- `outputs/config.json`
- `outputs/feature_descriptions.json`

2. 生成单样本 SHAP-LLM 报告：

```powershell
python .\generate_sample_report.py --sample-index 0
```

输出文件：

- `outputs/sample_0_shap_input.json`
- `outputs/sample_0_deepseek_report.md`

3. 启动交互界面：

```powershell
streamlit run .\app.py
```

在页面左侧输入测试集样本编号，即可查看预测概率、真实标签、全局 SHAP、局部 SHAP waterfall 图，并点击按钮生成自然语言解释报告。

## 当前实验结果

数据集为 CDC Diabetes Health Indicators，样本量为 253,680，训练集/测试集按 80/20 分层划分。模型为 XGBoost 二分类器，使用 `scale_pos_weight` 缓解类别不平衡。

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost_threshold_0.50 | 0.50 | 0.7201 | 0.3057 | 0.7932 | 0.4413 | 0.8273 |
| XGBoost_threshold_0.65 | 0.65 | 0.8039 | 0.3761 | 0.6178 | 0.4675 | 0.8273 |

F1 最优阈值为 `0.65`。该阈值下混淆矩阵为：

```text
[[36422, 7245],
 [ 2702, 4367]]
```

全局 SHAP Top 5 特征：

| Rank | Feature | MeanAbsSHAP | Direction |
|---:|---|---:|---|
| 1 | GenHlth | 0.6459 | 特征值越高越推动高风险预测 |
| 2 | HighBP | 0.4528 | 特征值越高越推动高风险预测 |
| 3 | BMI | 0.4168 | 特征值越高越推动高风险预测 |
| 4 | Age | 0.4127 | 特征值越高越推动高风险预测 |
| 5 | HighChol | 0.2926 | 特征值越高越推动高风险预测 |

## 提示工程策略

LLM 输入采用结构化 JSON，包含：

- 模型任务、阈值、预测概率、预测标签与真实标签；
- 全局 SHAP Top 特征、特征含义、MeanAbsSHAP 和方向；
- 当前样本局部 SHAP Top 特征、原始特征值和影响方向；
- 医学解释限制和误判复核提示。

系统提示约束 LLM 只能基于 JSON 解释，禁止编造特征和数值，必须区分“模型预测逻辑”和“医学因果关系”，并在预测标签与真实标签不一致时提示人工复核。

## 注意事项

- `outputs/run_log.txt` 记录了一次完整运行日志。
- 本项目报告用于机器学习模型解释，不构成医学诊断。
