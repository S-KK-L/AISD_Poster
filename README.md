# HEARTS Reproduction & Adaptation: Chinese Stereotype Detection

## Overview

This repository contains the coursework project **"Reproducing and Adapting HEARTS for Chinese Social Media."**

The project consists of two main parts:

* **Replication (Part A):** Successfully reproducing the original HEARTS baseline results (BERT, ALBERT, DistilBERT) on the English MGSD dataset.
* **Adaptation (Part B):** Extending the framework to the Chinese context using localized datasets (Weibo/Zhihu), adapted architectures (RoBERTa-wwm, MacBERT), and explainable AI analysis.

---

## 📂 Project Structure & Key Files

### 1. Adaptation Experiment (Root Directory)
These files represent the core contribution (Part B), focusing on Chinese stereotype detection.

| File Name | Description |
| :--- | :--- |
| `Full_Experiment_Runner.py` | **Main Script.** Trains and compares 3 Chinese models (BERT, RoBERTa, MacBERT) and logs performance metrics. |
| `Train_Best_Model.py` | Re-trains the best-performing model (RoBERTa-wwm-ext) and saves the checkpoint for analysis. |
| `Explainability_Analysis.py` | Loads the saved model to generate LIME & SHAP visualizations for interpretability. |
| `Error_Analysis.py` | Detects False Negatives/Positives and generates `failure_cases.csv` for critical reflection. |
| `train.csv` / `test.csv` | The constructed Chinese dataset (with fine-grained labels 0-3). |
| `final_model_comparison.csv` | Final metrics (Accuracy, F1, Recall) for all adapted Chinese models. |
| `Chinese_emissions.csv` | Carbon footprint logs for the Chinese adaptation experiments (CodeCarbon). |
| `*.png` | Generated plots (e.g., `plot3_topics_all_models.png` for fine-grained analysis). |

### 2. Original Reproduction (Folder: Model Training and Evaluation)
This folder contains the reproduction of the original paper's experiments (Part A).

* **`BERT_Models_Fine_Tuning/`**: Contains scripts used to reproduce the English baselines.
* **`summary_table_result_output_*.csv`**: The reproduction results proving our baseline matches the original paper (within ±0.5% margin).

---

## 🚀 Quick Start (How to Run)

### Prerequisites

Install the required dependencies:

```bash
pip install -r requirements.txt
pip install shap lime codecarbon transformers datasets

Step 1: Run Model Comparison (Adaptation)
Train three Chinese models and compare their performance:

Bash

python Full_Experiment_Runner.py
Output: Generates final_model_comparison.csv and performance plots.

Step 2: Interpretability Analysis
First, ensure the best model is saved, then run LIME/SHAP analysis:

Bash

python Train_Best_Model.py  # Saves model to 'final_best_model_roberta'
python Explainability_Analysis.py
Output: Generates LIME HTML reports and SHAP plots in explainability_plots/.

Step 3: Error Analysis
Identify failure cases (False Negatives/Positives) for discussion:

Bash

python Error_Analysis.py
Output: Generates failure_cases.csv.

📊 Key Results
1. Replication Success (English)
We successfully replicated the original HEARTS baselines. For example, our BERT-base reproduction achieved 80.6% accuracy, deviating only -0.3% from the original paper (80.9%).

2. Adaptation Performance (Chinese)
We adapted the architecture to RoBERTa-wwm-ext, achieving:

F1-Score: 0.798 (Comparable to English baselines).

Carbon Emissions: Reduced by ~82% compared to baseline runs via FP16 optimization.

3. Critical Insight
Performance on Regional Bias (F1 0.75) is significantly lower than Gender/Race (F1 ~0.82), highlighting the challenge of detecting implicit cultural sarcasm in Chinese social media.

License
This project is licensed under the MIT License.

Acknowledgments
Original Paper: HEARTS: Enhancing Stereotype Detection with Explainable, Low-Carbon Models

Data Sources: Weibo, Zhihu, and COLDataset.