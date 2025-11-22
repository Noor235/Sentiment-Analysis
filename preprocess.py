import pandas as pd
import re

# ===== Configuration block =====
config = {
    "csv_path": "Reviews.csv",
    "sample_size": 100000,
    "text_col": "Text",
    "label_col": "Score",
    "cleaned_csv": "cleaned_reviews.csv"
}

print("Configuration set:")
for k, v in config.items():
    print(f"{k}: {v}")



df = pd.read_csv(config["csv_path"])
print("Original dataset shape:", df.shape)

df = df.sample(config["sample_size"], random_state=42)
print("Sampled dataset shape:", df.shape)

df = df[[config["text_col"], config["label_col"]]]
df.dropna(subset=[config["text_col"], config["label_col"]], inplace=True)
df = df[df[config["text_col"]].str.strip() != ""]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df[config["text_col"]] = df[config["text_col"]].apply(clean_text)
df = df[df[config["text_col"]].str.len() > 10]

df.to_csv(config["cleaned_csv"], index=False)
print("Saved", config["cleaned_csv"])

df.to_csv("cleaned_reviews.csv", index=False)
print("Saved cleaned_reviews.csv")