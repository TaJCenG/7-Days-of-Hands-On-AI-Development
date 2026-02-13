from transformers import pipeline

# Load a pre-trained sentiment analysis pipeline
sentiment_pipeline = pipeline("sentiment-analysis")

# Predict
result = sentiment_pipeline("I love this movie! It's fantastic.")
print(result)
# [{'label': 'POSITIVE', 'score': 0.9998}]

result = sentiment_pipeline("This film was boring and way too long.")
print(result)
# [{'label': 'NEGATIVE', 'score': 0.9991}]
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Tokenize input
inputs = tokenizer("I love this movie!", return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    prediction = torch.argmax(probabilities, dim=-1).item()
    print(f"Predicted class: {prediction} (0=NEG, 1=POS)")

from datasets import load_dataset

dataset = load_dataset("imdb")
print(dataset)
# DatasetDict with train (25k), test (25k), unsupervised
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Format for PyTorch
tokenized_datasets = tokenized_datasets.remove_columns(["text"])
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
tokenized_datasets.set_format("torch")

# Use a small subset for quick demo
train_dataset = tokenized_datasets["train"].shuffle(seed=42).select(range(2000))
test_dataset  = tokenized_datasets["test"].shuffle(seed=42).select(range(500))

from transformers import TrainingArguments, Trainer, pipeline

training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    logging_dir="./logs",
    logging_steps=10,
    save_total_limit=2,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

trainer.train()
model.save_pretrained("./my_finetuned_imdb")
tokenizer.save_pretrained("./my_finetuned_imdb")
fine_tuned_pipeline = pipeline("sentiment-analysis", model="./my_finetuned_imdb")
