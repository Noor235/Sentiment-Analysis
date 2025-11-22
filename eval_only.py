from datasets import load_from_disk
from transformers import DistilBertForSequenceClassification, TrainingArguments, Trainer
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(pred):
    preds = np.argmax(pred.predictions, axis=1)
    labels = pred.label_ids
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# Load dataset and saved model
dataset = load_from_disk("amazon_dataset")
test_dataset = dataset["test"]

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert_sentiment_model"
)

training_args = TrainingArguments(
    output_dir="eval_results",
    per_device_eval_batch_size=16
)

trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

eval_results = trainer.evaluate()
print("Final evaluation results:", eval_results)
