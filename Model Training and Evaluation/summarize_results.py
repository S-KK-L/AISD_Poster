import os
import pandas as pd
import glob

def extract_f1_from_report(file_path):
    """
    读取 classification_report.csv 并提取 macro avg F1 score
    """
    try:
        # 读取 CSV，将第一列作为索引 (这样可以直接通过 'macro avg' 找到行)
        df = pd.read_csv(file_path, index_col=0)
        
        # 你的截图显示 'macro avg' 在索引列中
        if 'macro avg' in df.index:
            f1_score = df.loc['macro avg', 'f1-score']
            return f1_score
        else:
            print(f"警告: 在 {file_path} 中未找到 'macro avg' 行")
            return None
    except Exception as e:
        print(f"错误: 无法读取 {file_path}. 原因: {e}")
        return None

def generate_summary_table(root_dir):
    """
    遍历指定目录，汇总所有结果
    """
    results_list = []

    # 1. 查找所有 classification_report.csv 文件
    # 使用 glob 递归查找，假设结构为: root_dir/train_set/test_set/classification_report.csv
    search_pattern = os.path.join(root_dir, "*", "*", "classification_report.csv")
    files = glob.glob(search_pattern)

    if not files:
        print(f"⚠️ 在 {root_dir} 下未找到任何 classification_report.csv 文件。")
        return

    print(f"📂 正在处理: {root_dir} (找到 {len(files)} 个文件)")

    for file_path in files:
        # 2. 从路径中解析训练集和测试集名称
        # 路径通常是: result_output_albertv2 / mgsd_trained / winoqueer / classification_report.csv
        parts = os.path.normpath(file_path).split(os.sep)
        
        # 根据你的目录结构：
        # 倒数第1个是文件名，倒数第2个是测试集名称，倒数第3个是训练集名称
        test_dataset = parts[-2]
        train_dataset = parts[-3]

        # 3. 提取 F1 分数
        f1 = extract_f1_from_report(file_path)

        if f1 is not None:
            # 将分数转换为百分比，保留1位小数 (例如 0.536 -> 53.6)
            f1_percent = round(f1 * 100, 1)
            
            results_list.append({
                "Training Data": train_dataset,
                "Test Data": test_dataset,
                "Macro F1 Score": f1_percent
            })

    # 4. 创建 DataFrame
    if not results_list:
        print("未提取到任何数据，请检查路径结构。")
        return

    df = pd.DataFrame(results_list)

    # 5. 生成透视表 (Pivot Table) - 类似论文 Table 1
    # 行索引是测试集，列索引是训练集，值是 F1 分数
    pivot_table = df.pivot(index="Test Data", columns="Training Data", values="Macro F1 Score")

    # 美化输出：将空值填充为 "-"
    pivot_table = pivot_table.fillna("-")

    # 获取模型名称用于标题（从文件夹名提取，例如 result_output_albertv2 -> ALBERT V2）
    model_name_display = root_dir.replace("result_output_", "").upper()

    print("\n" + "="*60)
    print(f"📊 {model_name_display} 结果汇总 (Macro F1 Score %)")
    print("="*60)
    print(pivot_table)
    print("="*60)

    # 6. 保存到文件
    output_filename = f"summary_table_{os.path.basename(root_dir)}.csv"
    pivot_table.to_csv(output_filename)
    print(f"✅ 表格已保存为: {output_filename}\n")

if __name__ == "__main__":
    # 定义需要汇总的三个文件夹名称列表
    # 请确保这些文件夹名字和你实际生成的文件夹名字完全一致
    target_folders = [
        "result_output_albertv2",
        "result_output_bert",
        "result_output_distilbert"
    ]

    print("🚀 开始批量提取模型结果...\n")

    for folder in target_folders:
        if os.path.exists(folder):
            generate_summary_table(folder)
        else:
            print(f"⚠️ 警告: 找不到文件夹 '{folder}'。跳过该模型。")
            print("-" * 50)
            
    print("🎉 所有任务已完成！")