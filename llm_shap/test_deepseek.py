from llm_client import DeepSeekClient


client = DeepSeekClient()

system_prompt = """
你是一个机器学习可解释性报告助手。
你的任务是把 SHAP 分析结果转换成普通用户可以理解的中文解释。
必须忠实于输入数据，不允许编造不存在的特征或结论。
"""

user_prompt = """
下面是一组模型解释结果：

预测任务：判断个人年收入是否超过 50K 美元
模型预测：超过 50K
预测概率：0.82

局部 SHAP 贡献：
1. capital-gain = 7298, SHAP = +1.24
2. education = Bachelors, SHAP = +0.48
3. hours-per-week = 55, SHAP = +0.32
4. age = 42, SHAP = +0.18
5. workclass = Private, SHAP = -0.05

请生成一段结构化中文解释，包括：
1. 总体预测结论
2. 主要正向驱动因素
3. 主要负向因素
4. 需要注意的局限性
"""

result = client.generate(system_prompt, user_prompt)

print(result)