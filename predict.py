"""Classify a review using local artifacts or the deployed Hugging Face repo."""
import argparse
import json
from pathlib import Path

import joblib
import torch
from huggingface_hub import snapshot_download

from network import build_model, clean_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", help="English movie review")
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    parser.add_argument("--repo-id", help="Download published model artifacts from this Hub repo")
    args = parser.parse_args()
    text = clean_text(args.text)
    if not text:
        parser.error("Please provide a non-empty review")
    folder = args.model_dir
    if args.repo_id:
        folder = Path(snapshot_download(
            args.repo_id, allow_patterns=["model.pt", "vectorizer.pkl", "config.json"]
        ))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    vectorizer = joblib.load(folder / "vectorizer.pkl")
    model = build_model(config["input_dim"], config["hidden_dim"], config["dropout"])
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        features = torch.from_numpy(vectorizer.transform([text]).toarray())
        probabilities = torch.softmax(model(features), dim=1)[0]
    label = int(probabilities.argmax())
    print(json.dumps({
        "label": config["labels"][str(label)],
        "confidence": round(float(probabilities[label]), 4),
        "probabilities": {"negative": float(probabilities[0]), "positive": float(probabilities[1])},
    }, indent=2))


if __name__ == "__main__":
    main()
