"""Train a TF-IDF + PyTorch neural network and save all inference artifacts."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from network import build_model, clean_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/imdb_balanced_10k.csv"))
    parser.add_argument("--output", type=Path, default=Path("model"))
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    with args.data.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    samples = {}
    for row in rows:
        text = clean_text(row["text"])
        label = int(row["label"])
        if label not in (0, 1) or not text:
            raise ValueError("Each review must contain text and a label of 0 or 1")
        key = text.casefold()
        if key in samples and samples[key][1] != label:
            raise ValueError("Duplicate reviews have conflicting labels")
        samples[key] = (text, label)
    texts, labels = zip(*samples.values())
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=seed, stratify=labels
    )

    # Fit the vocabulary and IDF values exclusively on the training partition.
    vectorizer = TfidfVectorizer(
        max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.98,
        dtype=np.float32, sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(train_texts)
    test_features = vectorizer.transform(test_texts)
    config = {
        "architecture": "TF-IDF -> Linear(64) -> ReLU -> Dropout(0.3) -> Linear(2)",
        "input_dim": train_features.shape[1], "hidden_dim": 64, "dropout": 0.3,
        "labels": {"0": "negative", "1": "positive"}, "seed": seed,
        "epochs": args.epochs, "batch_size": 256, "learning_rate": 0.001,
        "test_size": 0.2, "source_commit": os.getenv("GITHUB_SHA", "local"),
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "sklearn": sklearn.__version__, "numpy": np.__version__},
    }
    model = build_model(config["input_dim"], config["hidden_dim"], config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = torch.nn.CrossEntropyLoss()
    targets = torch.tensor(train_labels, dtype=torch.long)
    history = []
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_labels)).numpy()
        total_loss = 0.0
        for start in range(0, len(order), config["batch_size"]):
            batch = order[start:start + config["batch_size"]]
            features = torch.from_numpy(train_features[batch].toarray())
            optimizer.zero_grad()
            loss = criterion(model(features), targets[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        average_loss = total_loss / len(train_labels)
        history.append({"epoch": epoch + 1, "train_loss": average_loss})
        print(f"Epoch {epoch + 1}/{args.epochs}: loss={average_loss:.4f}", flush=True)

    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(test_labels), config["batch_size"]):
            batch = torch.from_numpy(test_features[start:start + config["batch_size"]].toarray())
            predictions.extend(model(batch).argmax(dim=1).tolist())
    metrics = {
        "accuracy": accuracy_score(test_labels, predictions),
        "f1_macro": f1_score(test_labels, predictions, average="macro"),
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            test_labels, predictions, labels=[0, 1], target_names=["negative", "positive"],
            output_dict=True, zero_division=0,
        ),
        "original_rows": len(rows), "unique_rows": len(samples),
        "duplicates_removed": len(rows) - len(samples),
        "train_rows": len(train_labels), "test_rows": len(test_labels),
        "class_counts": dict(Counter(labels)),
        "majority_baseline_accuracy": max(Counter(test_labels).values()) / len(test_labels),
        "history": history, "source_commit": config["source_commit"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "model.pt")
    joblib.dump(vectorizer, args.output / "vectorizer.pkl")
    for name, value in [("config.json", config), ("metrics.json", metrics)]:
        (args.output / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps({"accuracy": metrics["accuracy"], "f1_macro": metrics["f1_macro"]}), flush=True)


if __name__ == "__main__":
    main()
