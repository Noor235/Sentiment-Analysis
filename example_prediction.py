from datasets import load_from_disk
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import random

# 1. Load dataset and RESET format so we can see 'Text'
dataset = load_from_disk("amazon_dataset")
dataset.reset_format()          # 👈 important
test_dataset = dataset["test"]  # now rows will include 'Text' and 'labels'

# 2. Load tokenizer + fine-tuned model
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
model = DistilBertForSequenceClassification.from_pretrained("distilbert_sentiment_model")
model.eval()

def predict_stars(text: str) -> int:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    with torch.no_grad():
        outputs = model(**inputs)
        pred_class = torch.argmax(outputs.logits, dim=1).item()  # 0–4
    return pred_class + 1  # back to 1–5

# 3. Sample 3 random real examples from the test set
for i in range(3):
    idx = random.randint(0, len(test_dataset) - 1)
    example = test_dataset[idx]

    # After reset_format(), these keys should exist:
    # 'Text'  and  'labels'  (labels are 0–4)
    text = example["Text"]
    true_stars = int(example["labels"]) + 1

    pred_stars = predict_stars(text)

    print("=" * 80)
    print(f"Example {i+1}")
    print("Review text:")
    print(text[:400], "..." if len(text) > 400 else "")  # shorten for display
    print(f"\nTrue rating     : {true_stars} stars")
    print(f"Predicted rating: {pred_stars} stars")

