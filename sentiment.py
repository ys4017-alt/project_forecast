"""Fine-tune DistilBERT with LoRA on Financial PhraseBank, then score every news headline.

Run: uv run sentiment.py
Writes results/sentiment_model.csv (classifier accuracy against two baselines) and
results/news_daily.parquet (per stock and calendar day: number of headlines and their mean sentiment).
data.py reads the second file, which is kept in git so the rest of the pipeline runs without this step.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import DOWNLOAD_END, DOWNLOAD_START, TICKERS

BASE_MODEL = "distilbert-base-uncased"
LABELS = ["negative", "neutral", "positive"]
HEADLINES = "hf://datasets/benstaf/FNSPID-filtered-nasdaq-100/data/train-0000{}-of-00002.parquet"
EPOCHS, BATCH, MAX_TOKENS, SEED = 5, 32, 64, 0
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_phrasebank():
    """Sentences labelled by at least half of the annotators (4,846), split 80/10/10 at random."""
    path = hf_hub_download("takala/financial_phrasebank", "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset")
    with zipfile.ZipFile(path) as archive:
        lines = archive.read("FinancialPhraseBank-v1.0/Sentences_50Agree.txt").decode("latin-1").splitlines()
    pairs = [line.rsplit("@", 1) for line in lines if line.strip()]
    df = pd.DataFrame({"text": [text for text, _ in pairs], "label": [LABELS.index(label) for _, label in pairs]})
    order = np.random.default_rng(SEED).permutation(len(df))
    n_val = n_test = len(df) // 10
    df["split"] = "train"
    df.loc[order[:n_test], "split"] = "test"
    df.loc[order[n_test:n_test + n_val], "split"] = "val"
    return df


def load_headlines():
    """Headlines of the project's stocks, one row per (stock, day, title)."""
    path = Path("data/headlines.parquet")
    if path.exists():
        return pd.read_parquet(path)
    columns = ["Date", "Article_title", "Stock_symbol"]
    news = pd.concat(pd.read_parquet(HEADLINES.format(i), columns=columns) for i in (0, 1))
    news = news.rename(columns={"Date": "date", "Article_title": "title", "Stock_symbol": "ticker"}).dropna()
    news["date"] = pd.to_datetime(news["date"].str[:10])  # almost every headline has a date but no time
    news = news[news["ticker"].isin(TICKERS) & news["date"].between(DOWNLOAD_START, DOWNLOAD_END)]
    news = news.drop_duplicates(["ticker", "date", "title"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    path.parent.mkdir(exist_ok=True)
    news.to_parquet(path, index=False)
    return news


def build(lora):
    """DistilBERT classifier. With LoRA, small low-rank updates to the attention weights are trained.
    Without it, the pretrained model stays frozen and only the classification head is trained."""
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=len(LABELS))
    if lora:
        config = LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["q_lin", "v_lin"])
        return get_peft_model(model, config)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(("pre_classifier", "classifier"))
    return model


@torch.no_grad()
def predict(model, tokenizer, texts, batch=256):
    """Class probabilities, shape (len(texts), 3)."""
    model.eval()
    order = np.argsort([len(t) for t in texts])  # similar lengths together, so batches need little padding
    probs = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for start in range(0, len(texts), batch):
        idx = order[start:start + batch]
        tokens = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        probs[idx] = model(**tokens.to(DEVICE)).logits.softmax(-1).cpu().numpy()
    return probs


def accuracy(model, tokenizer, part):
    return float((predict(model, tokenizer, part["text"].tolist()).argmax(1) == part["label"].to_numpy()).mean())


def fine_tune(model, tokenizer, data, lr):
    """AdamW on cross-entropy. Keeps the weights from the epoch with the best validation accuracy."""
    model.to(DEVICE)
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    shuffle = torch.Generator().manual_seed(SEED)
    texts, labels = train["text"].tolist(), torch.tensor(train["label"].to_numpy())
    best, best_state = -1.0, None
    for epoch in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(texts), generator=shuffle).split(BATCH):
            tokens = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            loss = nn.functional.cross_entropy(model(**tokens.to(DEVICE)).logits, labels[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_accuracy = accuracy(model, tokenizer, val)
        print(f"  epoch {epoch + 1}: validation accuracy {val_accuracy:.3f}")
        if val_accuracy > best:
            best = val_accuracy
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora" in k or "classifier" in k}
    model.load_state_dict(best_state, strict=False)
    return sum(p.numel() for p in params)


if __name__ == "__main__":
    data = load_phrasebank()
    test = data[data["split"] == "test"]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    majority = data.loc[data["split"] == "train", "label"].mode()[0]
    rows = [{"model": f"always '{LABELS[majority]}'", "trained_parameters": 0, "val_accuracy": None,
             "test_accuracy": float((test["label"] == majority).mean())}]
    for name, lora, lr in [("DistilBERT, head only", False, 1e-3), ("DistilBERT + LoRA", True, 5e-4)]:
        print(name)
        torch.manual_seed(SEED)
        model = build(lora)
        n_trained = fine_tune(model, tokenizer, data, lr)
        rows.append({"model": name, "trained_parameters": n_trained,
                     "val_accuracy": accuracy(model, tokenizer, data[data["split"] == "val"]),
                     "test_accuracy": accuracy(model, tokenizer, test)})
    Path("results").mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv("results/sentiment_model.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False))

    # `model` is now the LoRA model. Sentiment of a headline = P(positive) - P(negative), between -1 and 1.
    news = load_headlines()
    probs = predict(model, tokenizer, news["title"].tolist())
    news["sentiment"] = probs[:, LABELS.index("positive")] - probs[:, LABELS.index("negative")]
    news.to_parquet("data/headlines_scored.parquet", index=False)
    daily = news.groupby(["ticker", "date"])["sentiment"].agg(headlines="count", sentiment="mean").reset_index()
    daily.to_parquet("results/news_daily.parquet", index=False)
    print(f"{len(news)} headlines scored, {len(daily)} stock-days with news")
    print(news.groupby("ticker")["date"].agg(["min", "count"]).to_string())
