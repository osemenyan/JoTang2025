import torch
import numpy as np
from transformers import AutoTokenizer, BertForSequenceClassification, Trainer, TrainingArguments, set_seed
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

set_seed(123)

max_length = 128
batch_size = 64
learning_rate = 2e-5
num_epochs = 4
output_dir = "./bert-sst2-finetuned"

dataset = load_dataset("glue", "sst2")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize(examples):
    temp=[]
    y=[]
    for x in examples["sentence"]:
        if x.strip() != "":
            x = x.lower()
            temp.append(x)   
    y = tokenizer(temp, truncation=True, padding="max_length", max_length=max_length)
    return y

tokenized_datasets = dataset.map(tokenize, batched=True)

model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
def metrics(predictions_labels):
    odd = predictions_labels[0]
    labels = predictions_labels[1]
    pred_labels = []

    for logit in odd:
        pred_labels.append(np.argmax(logit))
    acc= accuracy_score(labels, pred_labels)
    f1 = f1_score(labels, pred_labels)
    result = {"accuracy":acc,"f1":f1}
    return result


training_args = TrainingArguments(
    output_dir=output_dir,
    learning_rate=learning_rate,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    num_train_epochs=1,
    seed=123,
    report_to=None,
    fp16=True
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    compute_metrics = metrics
)
best_acc = 0.0
for epoch in range(num_epochs):

    trainer.train()  
    results = trainer.evaluate(tokenized_datasets["validation"])
    acc = results["eval_accuracy"]
    
    
    # 保存最佳 checkpoint
    if acc > best_acc:
        best_acc = acc
        best_model_dir = os.path.join(output_dir, "best_model")
        model.save_pretrained(best_model_dir)
        tokenizer.save_pretrained(best_model_dir)
       
best_model = BertForSequenceClassification.from_pretrained(best_model_dir).to("cuda:0")
best_tokenizer = AutoTokenizer.from_pretrained(best_model_dir)
trainer.model = best_model
results = trainer.evaluate(tokenized_datasets["validation"])

print(f"验证集准确率: {results['eval_accuracy']:.4f}")
print(f"验证集F1分数: {results['eval_f1']:.4f}")



