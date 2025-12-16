import os
import pandas as pd
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from sklearn.metrics import confusion_matrix

# ================= Configuration =================
# Path to your best saved model (from the previous step)
MODEL_PATH = "final_best_model_roberta" 
TEST_FILE = "test.csv"
OUTPUT_FILE = "failure_cases.csv"
# ===============================================

def analyze_errors():
    print(f"Loading model from {MODEL_PATH}...")
    
    # 1. Load Model and Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    except OSError:
        print(f"Error: Model not found at {MODEL_PATH}. Please ensure you ran 'Train_Best_Model.py' first.")
        return

    # 2. Load Test Data
    print(f"Loading test data from {TEST_FILE}...")
    df_test = pd.read_csv(TEST_FILE)
    
    # Standardize column names
    if 'TEXT' in df_test.columns: df_test.rename(columns={'TEXT': 'text'}, inplace=True)
    
    # Drop NaNs and ensure integer labels
    df_test = df_test.dropna(subset=['text', 'label', 'topic'])
    df_test['label'] = df_test['label'].astype(int)
    
    # 3. Run Inference (Use GPU if available)
    print("Running inference...")
    device = 0 if torch.cuda.is_available() else -1
    pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device=device, truncation=True, max_length=128)
    
    predictions = pipe(df_test['text'].tolist(), batch_size=32)
    
    # Parse predictions
    pred_labels = []
    for p in predictions:
        # Handle 'LABEL_1' (Stereotype) vs 'LABEL_0' (Unrelated)
        if '1' in p['label']:
            pred_labels.append(1)
        else:
            pred_labels.append(0)
            
    df_test['pred'] = pred_labels
    
    # 4. Identify Failure Cases
    # False Negatives (FN): Label=1 (Stereotype), Pred=0 (Unrelated) -> The model MISSED the bias
    # False Positives (FP): Label=0 (Unrelated), Pred=1 (Stereotype) -> The model OVER-REACTED
    
    df_fn = df_test[(df_test['label'] == 1) & (df_test['pred'] == 0)].copy()
    df_fp = df_test[(df_test['label'] == 0) & (df_test['pred'] == 1)].copy()
    
    df_fn['error_type'] = "False Negative (Missed Stereotype)"
    df_fp['error_type'] = "False Positive (False Alarm)"
    
    # Combine and save
    all_errors = pd.concat([df_fn, df_fp])
    all_errors.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nAnalysis Complete. Found {len(all_errors)} errors.")
    print(f"  - False Negatives: {len(df_fn)}")
    print(f"  - False Positives: {len(df_fp)}")
    print(f"Error log saved to: {OUTPUT_FILE}")
    
    # 5. Print some examples for immediate inspection
    print("\n" + "="*50)
    print("TOP 3 FALSE NEGATIVES (Implicit Bias Missed by Model)")
    print("="*50)
    for i, row in df_fn.head(3).iterrows():
        print(f"Topic: {row['topic']}")
        print(f"Text:  {row['text']}")
        print("-" * 30)

    print("\n" + "="*50)
    print("TOP 3 FALSE POSITIVES (Model Over-sensitive)")
    print("="*50)
    for i, row in df_fp.head(3).iterrows():
        print(f"Topic: {row['topic']}")
        print(f"Text:  {row['text']}")
        print("-" * 30)

if __name__ == "__main__":
    analyze_errors()