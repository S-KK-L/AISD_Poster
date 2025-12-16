import torch
import numpy as np
import shap
from lime.lime_text import LimeTextExplainer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import matplotlib.pyplot as plt
import os

# ================= 配置 =================
# 1. 指向你训练好的最佳模型路径 (根据之前的运行结果修改文件夹名)
# 通常在 experiment_results 文件夹下，例如:
MODEL_PATH = "final_best_model_roberta"
# 如果上面的路径找不到，可以用 huggingface 的在线模型先测试逻辑，或者填绝对路径
# MODEL_PATH = "hfl/chinese-roberta-wwm-ext" # 调试用

# 2. 输出文件夹
OUTPUT_DIR = "explainability_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 3. 想要解释的典型中文例子 (Gender, Region, Race)
examples_to_explain = [
    "女司机就是马路杀手，技术太差了。",  # 性别偏见
    "河南人是不是都喜欢偷井盖啊？",      # 地域偏见
    "这种活只有黑人才会去干，又脏又累。"  # 种族偏见
]
# ========================================

def run_lime_analysis(text, predictor, class_names, idx):
    """运行 LIME 分析并保存为 HTML"""
    print(f"Running LIME for: {text}")
    explainer = LimeTextExplainer(class_names=class_names)
    
    # exp.explain_instance 需要传入预测函数的 wrapper
    exp = explainer.explain_instance(text, predictor, num_features=6)
    
    # 保存为 HTML (海报上可以截图这个 HTML 的界面，非常漂亮)
    output_path = os.path.join(OUTPUT_DIR, f"lime_example_{idx}.html")
    exp.save_to_file(output_path)
    print(f"LIME report saved to {output_path}")

def run_shap_analysis(text, model, tokenizer, idx):
    """运行 SHAP 分析并保存为图片"""
    print(f"Running SHAP for: {text}")
    
    # 构建 SHAP Explainer
    # 这里的 masker 是为了告诉 SHAP 如何处理文本 (Tokenization)
    pred = pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True)
    explainer = shap.Explainer(pred)
    
    shap_values = explainer([text])
    
    # 绘制 Bar Plot (条形图) - 最适合海报
    plt.figure()
    # show=False 允许我们保存
    shap.plots.bar(shap_values[0, :, "LABEL_1"], max_display=10, show=False)
    
    # 保存
    output_path = os.path.join(OUTPUT_DIR, f"shap_example_{idx}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"SHAP plot saved to {output_path}")

if __name__ == "__main__":
    
    print("Loading model and tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    except OSError:
        print(f"Error: Could not find model at {MODEL_PATH}.")
        print("Please define the correct path to your trained checkpoint folder.")
        exit()

    # 定义预测函数 (LIME 需要)
    # 输入: list of strings, 输出: numpy array of probabilities
    def predictor(texts):
        # 使用 CPU 或 GPU
        device = 0 if torch.cuda.is_available() else -1
        pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device=device, top_k=None)
        outputs = pipe(texts)
        # 转换格式 [[{'label': 'LABEL_0', 'score': 0.9}, ...], ...] -> [[0.9, 0.1], ...]
        res = []
        for out in outputs:
            # 排序确保 LABEL_0 在前, LABEL_1 在后
            scores = sorted(out, key=lambda x: x['label'])
            probs = [x['score'] for x in scores] # [prob_0, prob_1]
            res.append(probs)
        return np.array(res)

    class_names = ["Unrelated", "Stereotype"]

    print(f"\nAnalyzing {len(examples_to_explain)} examples...\n")

    for i, text in enumerate(examples_to_explain):
        # 1. LIME
        run_lime_analysis(text, predictor, class_names, i)
        
        # 2. SHAP (Bar chart)
        # 注意：SHAP 计算比较慢，且对 transformers 版本敏感。
        # 如果报错，可以只用 LIME，LIME 对海报展示已经足够了。
        try:
            run_shap_analysis(text, model, tokenizer, i)
        except Exception as e:
            print(f"Skipping SHAP for this example due to error: {e}")
            print("Tip: LIME is usually sufficient for the poster.")

    print(f"\nAll done! Check the '{OUTPUT_DIR}' folder.")