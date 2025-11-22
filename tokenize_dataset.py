import pandas as pd
from datasets import Dataset
from transformers import DistilBertTokenizerFast

# 1. Load the cleaned CSV
df = pd.read_csv("cleaned_reviews.csv")
print("Cleaned dataset shape:", df.shape)

# 2. Shift labels from 1–5 to 0–4 (DistilBERT expects labels starting at 0)
df["Score"] = df["Score"] - 1

# 3. Create a Hugging Face Dataset from the DataFrame
dataset = Dataset.from_pandas(df)

# 4. Load tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# 5. Tokenization function
def tok(batch):
    return tokenizer(
        batch["Text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

# 6. Apply tokenization to the whole dataset
dataset = dataset.map(tok, batched=True)

# 7. Show one example of the tokenized data (for the report figure)
example = dataset[0]
print("Example tokenized input:")
print({
    "label": example["Score"],
    "input_ids": example["input_ids"]
})

# 8. Train / test split
dataset = dataset.train_test_split(test_size=0.2, seed=42)

# 9. Tell HF which columns to use as tensors
dataset = dataset.with_format(
    type="torch",
    columns=["input_ids", "attention_mask", "Score"]
)

# 10. Rename label column to 'labels' (what Trainer expects)
dataset = dataset.rename_column("Score", "labels")

# 11. Save dataset to disk
dataset.save_to_disk("amazon_dataset")
print("Saved HuggingFace dataset to amazon_dataset/")
