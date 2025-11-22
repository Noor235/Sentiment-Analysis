import torch
import numpy as np
import pandas as pd
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from lime.lime_text import LimeTextExplainer

# -----------------------------
# 0. Config
# -----------------------------
MODEL_DIR = "distilbert_sentiment_model"      # folder where you saved the fine-tuned model
DATA_PATH = "cleaned_reviews.csv"            # your cleaned CSV (with Text + Score)

# -----------------------------
# 1. Load tokenizer & fine-tuned model
# -----------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

class_names = ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]

# -----------------------------
# 2. Function LIME will call
#    Input: list of texts
#    Output: numpy array (n_samples, n_classes) with probabilities
# -----------------------------
def predict_proba(texts):
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)
        probs = torch.softmax(outputs.logits, dim=-1)

    return probs.cpu().numpy()

# -----------------------------
# 3. Load dataset and pick ONE random review
# -----------------------------
df = pd.read_csv(DATA_PATH)

# Expecting columns: "Text" and "Score" (Score = 1..5)
sample_row = df.sample(1).iloc[0]
review_text = str(sample_row["Text"])
true_rating = int(sample_row["Score"])       # original label 1–5

# -----------------------------
# 4. Build explainer and get explanation
# -----------------------------
explainer = LimeTextExplainer(class_names=class_names)

exp = explainer.explain_instance(
    review_text,
    predict_proba,
    num_features=10,   # top 10 important tokens
    labels=[0, 1, 2, 3, 4]
)

# -----------------------------
# 5. Show prediction + important words
# -----------------------------
pred_probs = predict_proba([review_text])[0]
pred_class_idx = int(np.argmax(pred_probs))   # 0..4
pred_stars = pred_class_idx + 1               # 1..5

print("REVIEW TEXT:")
print(review_text)
print("\nTrue rating     :", true_rating, "stars")
print("Predicted rating:", pred_stars, "stars")
print("Probabilities   :", pred_probs)

print("\nTop words contributing to this prediction (LIME):")
word_weights = exp.as_list(label=pred_class_idx)
for word, weight in word_weights:
    print(f"{word:20s} {weight:+.3f}")

# -----------------------------
# 6. Simple natural-language summary
# -----------------------------
# Split into positive and negative contributors
positives = [(w, wgt) for w, wgt in word_weights if wgt > 0]
negatives = [(w, wgt) for w, wgt in word_weights if wgt < 0]

# Sort by absolute impact (strongest first)
positives = sorted(positives, key=lambda x: abs(x[1]), reverse=True)
negatives = sorted(negatives, key=lambda x: abs(x[1]), reverse=True)

top_pos_words = [w for w, _ in positives[:3]]
top_neg_words = [w for w, _ in negatives[:3]]

print("\nINTERPRETATION SUMMARY:")
if top_neg_words:
    print(f"- The model pushed the rating DOWN mainly because of: {', '.join(repr(w) for w in top_neg_words)}.")
if top_pos_words:
    print(f"- It pushed the rating UP due to: {', '.join(repr(w) for w in top_pos_words)}.")

if not top_neg_words and not top_pos_words:
    print("- LIME did not find any strong token-level contributions for this example.")
