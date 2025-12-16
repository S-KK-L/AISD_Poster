import os
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, pipeline
from datasets import Dataset
from codecarbon import EmissionsTracker

# ================= Configuration =================
# 1. Models to compare (Baseline vs. SOTA Chinese models)
MODELS_TO_COMPARE = [
    "bert-base-chinese",             # Baseline
    "hfl/chinese-roberta-wwm-ext",   # Challenger 1 (Whole Word Masking)
    "hfl/chinese-macbert-base"       # Challenger 2 (MacBERT)
]

# 2. Dataset Paths (Ensure these match your actual filenames)
# The CSVs must contain: 'text', 'label', 'topic' (or 'group')
TRAIN_FILE = "train.csv" 
TEST_FILE = "test.csv"

# 3. Output Directory for results
RESULTS_BASE_DIR = "experiment_results"
os.makedirs(RESULTS_BASE_DIR, exist_ok=True)
# ===============================================

def prepare_data():
    """
    Load and preprocess the full dataset (Gender + Race + Region).
    """
    print("Loading raw data...")
    
    # Check if files exist
    if not os.path.exists(TRAIN_FILE) or not os.path.exists(TEST_FILE):
        raise FileNotFoundError(f"Data files not found. Please ensure {TRAIN_FILE} and {TEST_FILE} exist.")

    df_train = pd.read_csv(TRAIN_FILE)
    df_test = pd.read_csv(TEST_FILE)
    
    # Rename columns to standard 'text' if necessary (based on your uploaded file structure)
    mapper = {'TEXT': 'text'} 
    df_train = df_train.rename(columns=mapper)
    df_test = df_test.rename(columns=mapper)
    
    # Ensure labels are integers
    df_train['label'] = df_train['label'].astype(int)
    df_test['label'] = df_test['label'].astype(int)
    
    # Drop rows with missing values
    df_train = df_train.dropna(subset=['text', 'label', 'topic'])
    df_test = df_test.dropna(subset=['text', 'label', 'topic'])
    
    print(f"Full Training Data Size: {len(df_train)}")
    print(f"Full Test Data Size: {len(df_test)}")
    print("Topic Distribution in Test Set:\n", df_test['topic'].value_counts())
    
    return df_train, df_test

def train_and_eval_pipeline(model_name, train_df, test_df):
    """
    Fine-tune and evaluate a single model.
    Returns a dictionary of metrics.
    """
    clean_name = model_name.replace('/', '_')
    print(f"\n{'='*40}\nRunning Experiment: {model_name}\n{'='*40}")
    
    # --- 1. Initialization ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    # Convert Pandas DataFrame to Hugging Face Dataset
    train_ds = Dataset.from_pandas(train_df[['text', 'label']])
    eval_ds = Dataset.from_pandas(test_df[['text', 'label']]) 
    
    # Tokenization function
    def tokenize(batch):
        return tokenizer(batch['text'], padding="max_length", truncation=True, max_length=128)
    
    train_ds = train_ds.map(tokenize, batched=True)
    eval_ds = eval_ds.map(tokenize, batched=True)
    
    # --- 2. Training ---
    output_dir = os.path.join(RESULTS_BASE_DIR, f"checkpoint_{clean_name}")
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,              # Efficient training for coursework
        per_device_train_batch_size=32,  # Optimized for RTX 4090
        per_device_eval_batch_size=64,
        fp16=True,                       # Mixed precision for speed
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="no",              # Do not save checkpoints to save space
        report_to="none"
    )
    
    # We use a simple metrics function during training just for monitoring
    def compute_metrics_train(p):
        preds = np.argmax(p.predictions, axis=1)
        return {"acc": accuracy_score(p.label_ids, preds)}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics_train
    )
    
    # Track CO2 emissions
    tracker = EmissionsTracker(project_name=clean_name, output_dir=RESULTS_BASE_DIR)
    tracker.start()
    
    trainer.train()
    
    emissions = tracker.stop()
    
    # --- 3. Comprehensive Evaluation (Inference) ---
    print(f"Evaluating {model_name} on Test Set...")
    
    # Use pipeline for easy batch inference on GPU (device=0)
    pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device=0, truncation=True, max_length=128)
    
    # Get predictions
    texts = test_df['text'].tolist()
    preds_raw = pipe(texts, batch_size=64)
    
    # Parse predictions
    preds = []
    for p in preds_raw:
        # Handle label formats like 'LABEL_1' or '1'
        label_str = p['label']
        if '1' in label_str:
            preds.append(1)
        else:
            preds.append(0)
            
    # Add predictions to dataframe for analysis
    test_df_copy = test_df.copy()
    test_df_copy['pred'] = preds
    
    # --- 4. Metrics Calculation & CSV Saving ---
    
    y_true = test_df_copy['label']
    y_pred = test_df_copy['pred']
    
    # A. Global Metrics
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"\n>>> Model: {model_name}")
    print(f"Global Accuracy: {acc:.4f} | F1 Score: {f1:.4f}")
    
    # B. Detailed Classification Report (Per Class)
    # This matches the original paper's style of detailed breakdown
    report_dict = classification_report(y_true, y_pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_path = os.path.join(RESULTS_BASE_DIR, f"classification_report_{clean_name}.csv")
    report_df.to_csv(report_path)
    print(f"Saved detailed classification report to: {report_path}")

    # C. Fine-grained Analysis (By Topic)
    topic_metrics = {}
    topics = test_df_copy['topic'].unique()
    
    for topic in topics:
        subset = test_df_copy[test_df_copy['topic'] == topic]
        t_acc = accuracy_score(subset['label'], subset['pred'])
        t_f1 = f1_score(subset['label'], subset['pred'])
        topic_metrics[f"F1_{topic}"] = t_f1
        topic_metrics[f"Acc_{topic}"] = t_acc
        
    # --- 5. Return Summary for Final Table ---
    summary = {
        "Model": model_name,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "CO2_kg": emissions
    }
    # Merge topic metrics into summary
    summary.update(topic_metrics)
    
    return summary

# ================= Main Execution =================
if __name__ == "__main__":
    
    # 1. Prepare Data
    full_train, full_test = prepare_data()
    
    all_results = []
    
    # 2. Run Experiment Loop
    for model_name in MODELS_TO_COMPARE:
        res = train_and_eval_pipeline(model_name, full_train, full_test)
        all_results.append(res)
        
    # 3. Save Final Comparison CSV
    final_df = pd.DataFrame(all_results)
    
    # Reorder columns for readability (Model first, then global metrics, then topics)
    cols = ["Model", "Accuracy", "F1_Score", "Precision", "Recall", "CO2_kg"]
    # Add dynamic topic columns
    topic_cols = [c for c in final_df.columns if c not in cols]
    final_df = final_df[cols + topic_cols]
    
    final_csv_path = os.path.join(RESULTS_BASE_DIR, "final_model_comparison.csv")
    final_df.to_csv(final_csv_path, index=False)
    
    print("\n\n" + "="*50)
    print(f"EXPERIMENT COMPLETED SUCCESSFULLY")
    print(f"Final summary saved to: {final_csv_path}")
    print("="*50)
    print(final_df.to_string())