# src/evaluate.py
import os
import argparse
import json
import re
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# -----------------------
# Helper functions
# -----------------------
def find_columns(df):
    task_col = None
    user_col = None
    for c in df.columns:
        if 'task' in c.lower() or 'description' in c.lower():
            task_col = c
        if 'assigned' in c.lower() or 'user' in c.lower() or 'assignee' in c.lower():
            user_col = c
    return task_col, user_col

def safe_load(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what} not found at {path}")
    return joblib.load(path)

def plot_confusion(cm, labels, outpath):
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha='right')
    plt.yticks(tick_marks, labels)
    fmt = 'd'
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def simulated_gemini_assignments(df_ref, vectorizer, task_col, assigned_col):
    """
    Simulated Gemini: uses cosine similarity against the reference tasks (df_ref),
    returns predicted assigned_user (from most similar training row), confidence (sim score),
    and a short reasoning string.
    """
    texts_ref = df_ref[task_col].astype(str).tolist()
    ref_assigned = df_ref[assigned_col].astype(str).tolist()
    ref_tfidf = vectorizer.transform(texts_ref)

    results = []
    for idx, row in df_ref.iterrows():
        q = row[task_col]
        q_vec = vectorizer.transform([q])
        sims = cosine_similarity(q_vec, ref_tfidf).flatten()
        top = int(np.argmax(sims))
        pred_user = ref_assigned[top]
        conf = float(sims[top])
        toks_q = set(re.findall(r'\w+', q.lower()))
        toks_ref = set(re.findall(r'\w+', texts_ref[top].lower()))
        common = list(toks_q & toks_ref)
        reasoning = f"Matched to example: \"{texts_ref[top]}\". Common keywords: {', '.join(common[:6]) or 'none'}."
        results.append({
            "task": q,
            "predicted_user": pred_user,
            "confidence": conf,
            "reasoning": reasoning
        })
    return results

# -----------------------
# Main evaluation routine
# -----------------------
def evaluate(args):
    # paths
    data_path = args.data
    model_path = args.model
    vectorizer_path = args.vectorizer
    label_encoder_path = args.label_encoder
    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)

    # 1. load dataset
    print("Loading dataset:", data_path)
    df = pd.read_excel(data_path) if data_path.lower().endswith(('.xls','.xlsx')) else pd.read_csv(data_path)
    task_col, assigned_col = find_columns(df)
    if not task_col or not assigned_col:
        raise KeyError("Could not detect task / assigned_user columns automatically. Check your dataset column names.")
    print(f"Using task column: '{task_col}', assigned-user column: '{assigned_col}'")

    # 2. load artifacts
    print("Loading artifacts...")
    model = safe_load(model_path, "Model")
    vectorizer = safe_load(vectorizer_path, "Vectorizer")
    label_encoder = safe_load(label_encoder_path, "Label encoder")

    # 3. restrict to samples whose true label is known to the label encoder
    known_classes = set(label_encoder.classes_)
    mask = df[assigned_col].astype(str).isin(known_classes)
    if not mask.all():
        print("⚠️ Warning: Some rows have assigned_user not seen during model training. They will be skipped.")
    eval_df = df[mask].reset_index(drop=True)

    # 4. prepare X and y
    texts = eval_df[task_col].astype(str).tolist()
    y_true_names = eval_df[assigned_col].astype(str).tolist()
    y_true_enc = label_encoder.transform(y_true_names)
    X = vectorizer.transform(texts)

    # 5. ML+NLP predictions
    print("🔮 Predicting with ML model...")
    y_pred_enc = model.predict(X)
    y_pred_names = label_encoder.inverse_transform(y_pred_enc)

    # 6. metrics
    acc = accuracy_score(y_true_enc, y_pred_enc)
    report = classification_report(y_true_enc, y_pred_enc, target_names=list(label_encoder.classes_), output_dict=True)
    cm = confusion_matrix(y_true_enc, y_pred_enc)

    # save predictions CSV
    pred_df = pd.DataFrame({
        "task": texts,
        "true_user": y_true_names,
        "predicted_user_ml": y_pred_names
    })
    pred_csv = os.path.join(out_dir, "ml_predictions.csv")
    pred_df.to_csv(pred_csv, index=False)
    print("✅ Saved ML predictions to:", pred_csv)

    # save metrics JSON + TXT
    ml_results = {"accuracy": acc, "report": report}
    with open(os.path.join(out_dir, "ml_nlp_results.json"), "w", encoding="utf-8") as f:
        json.dump(ml_results, f, indent=2)
    with open(os.path.join(out_dir, "ml_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc}\n\n")
        f.write(classification_report(y_true_enc, y_pred_enc, target_names=list(label_encoder.classes_)))

    # confusion matrix image
    cm_path = os.path.join(out_dir, "ml_confusion_matrix.png")
    plot_confusion(cm, list(label_encoder.classes_), cm_path)
    print("🖼️  Saved confusion matrix to:", cm_path)

    # 7. Simulated Gemini evaluation
    print("🧠 Running simulated Gemini evaluation...")
    sim_results = simulated_gemini_assignments(eval_df, vectorizer, task_col, assigned_col)
    sim_df = pd.DataFrame(sim_results)
    sim_df["true_user"] = y_true_names
    sim_acc = float((sim_df["predicted_user"] == sim_df["true_user"]).mean())
    sim_outpath = os.path.join(out_dir, "gemini_results.csv")
    sim_df.to_csv(sim_outpath, index=False)
    with open(os.path.join(out_dir, "gemini_results_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"accuracy": sim_acc}, f, indent=2)
    print("✅ Saved simulated Gemini results to:", sim_outpath)

    # 8. Comparison summary
    comparison = {
        "ml": {"accuracy": acc},
        "gemini_simulated": {"accuracy": sim_acc},
        "samples_evaluated": int(len(eval_df))
    }
    with open(os.path.join(out_dir, "model_comparison_summary.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print("📊 Saved summary to:", os.path.join(out_dir, "model_comparison_summary.json"))
    print(f"\n✨ Done! ML accuracy={acc:.2f}, Simulated Gemini accuracy={sim_acc:.2f}")
    print(f"All outputs in: {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate ML+NLP model and simulated Gemini")
    p.add_argument("--data", required=True, help="Path to dataset (CSV or XLSX)")
    p.add_argument("--model", default="outputs/trained_model.pkl", help="Path to model file")
    p.add_argument("--vectorizer", default="outputs/vectorizer.pkl", help="Path to vectorizer file")
    p.add_argument("--label_encoder", default="outputs/label_encoder.pkl", help="Path to label encoder file")
    p.add_argument("--outdir", default="outputs/evaluation", help="Output directory")
    args = p.parse_args()
    evaluate(args)
