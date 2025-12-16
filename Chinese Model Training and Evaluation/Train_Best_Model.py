import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# ================= 配置 =================
# 我们只训练表现最好的那个模型，用于后续生成 SHAP/LIME 图
MODEL_NAME = "hfl/chinese-roberta-wwm-ext" 
TRAIN_FILE = "train.csv" 
TEST_FILE = "test.csv"

# 最终模型保存的路径 (记住这个路径，下一步要用！)
OUTPUT_DIR = "final_best_model_roberta"
# ========================================

def prepare_data():
    print("Loading data...")
    df_train = pd.read_csv(TRAIN_FILE)
    df_test = pd.read_csv(TEST_FILE)
    
    # 简单的列名处理
    if 'TEXT' in df_train.columns: df_train.rename(columns={'TEXT': 'text'}, inplace=True)
    if 'TEXT' in df_test.columns: df_test.rename(columns={'TEXT': 'text'}, inplace=True)
    
    # 确保标签是整数
    df_train = df_train.dropna(subset=['text', 'label'])
    df_train['label'] = df_train['label'].astype(int)
    df_test = df_test.dropna(subset=['text', 'label'])
    df_test['label'] = df_test['label'].astype(int)
    
    return df_train, df_test

def train_and_save():
    print(f"Training {MODEL_NAME} and SAVING it to {OUTPUT_DIR}...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    df_train, df_test = prepare_data()
    train_ds = Dataset.from_pandas(df_train[['text', 'label']])
    eval_ds = Dataset.from_pandas(df_test[['text', 'label']])
    
    def tokenize(batch):
        return tokenizer(batch['text'], padding="max_length", truncation=True, max_length=128)
    
    train_ds = train_ds.map(tokenize, batched=True)
    eval_ds = eval_ds.map(tokenize, batched=True)
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,              
        per_device_train_batch_size=32,  
        fp16=True,                       
        save_strategy="epoch",          # <--- 【关键修改】改为 epoch，每个epoch保存一次
        save_total_limit=1,             # 只保留最新的一个，防止占满硬盘
        evaluation_strategy="epoch",
        load_best_model_at_end=True,    # 训练完自动加载效果最好的那个
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )
    
    trainer.train()
    
    # 【最重要的一步】手动保存最终模型
    print(f"Saving final model to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done! Model saved successfully.")

if __name__ == "__main__":
    train_and_save()