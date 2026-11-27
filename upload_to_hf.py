"""Publish one complete, CI-produced model bundle in one Hub commit."""
import json
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi


def main():
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("Add the HF_TOKEN GitHub Actions secret, then rerun this workflow.")
    repo_id = os.environ.get("HF_REPO_ID", "liuzimeng222/imdb-sentiment-nn")
    metrics = json.loads(Path("model/metrics.json").read_text(encoding="utf-8"))
    config = json.loads(Path("model/config.json").read_text(encoding="utf-8"))
    card = f"""---
language: en
library_name: pytorch
tags:
- sentiment-analysis
- text-classification
- tf-idf
- neural-network
- github-actions
datasets:
- stanfordnlp/imdb
metrics:
- accuracy
- f1
---
# IMDB Sentiment Neural Network

Author: Liu Zimeng (26723805).

TF-IDF with up to 10,000 unigram/bigram features and a 64-unit PyTorch feedforward classifier.
Trained on the instructor-provided `imdb_balanced_10k.csv` subset.
An 80/20 stratified split uses seed 42. The vectorizer is fitted on training reviews only.
Duplicates are removed before splitting. The test set is evaluated after the fixed training schedule.

## Results from this GitHub Actions run

| Metric | Result |
| --- | --- |
| Test accuracy | {metrics['accuracy']:.4f} |
| Macro F1 | {metrics['f1_macro']:.4f} |
| Training reviews | {metrics['train_rows']} |
| Test reviews | {metrics['test_rows']} |
| Duplicate reviews removed | {metrics['duplicates_removed']} |

See `metrics.json` for the confusion matrix, per-class report, and training losses.

## Use

```bash
pip install -r requirements.txt
python predict.py --repo-id {repo_id} "A wonderful film with great acting."
```

Run this from a downloaded or cloned copy of the source files.
The checkpoint contains a state dictionary and loads with `weights_only=True`.
The pickled vectorizer requires a trusted source and the recorded library versions.

## Provenance

- GitHub source: https://github.com/liuzimeng222-sys/imdb-sentiment-nn
- Source commit: `{config['source_commit']}`
- Actions run: https://github.com/{os.getenv('GITHUB_REPOSITORY', 'liuzimeng222-sys/imdb-sentiment-nn')}/actions/runs/{os.getenv('GITHUB_RUN_ID', '')}
- Dataset SHA-256: `{config['dataset_sha256']}`
- Course dataset: https://gitee.com/lundechen/data_engineering_master_2026_fall/tree/master/session-400/datasets

All model artifacts are trained and published by GitHub Actions.
The evaluation reflects this course subset and split. Short inputs, sarcasm, and non-English text may perform poorly.
Softmax confidence is an uncalibrated model score.
"""
    Path("model/README.md").write_text(card, encoding="utf-8")
    files = {name: Path("model") / name for name in [
        "model.pt", "vectorizer.pkl", "config.json", "metrics.json", "README.md"
    ]}
    for name in ["train.py", "predict.py", "network.py", "upload_to_hf.py", "requirements.txt"]:
        files[name] = Path(name)
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    commit = api.create_commit(
        repo_id=repo_id, repo_type="model",
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                    for name, path in files.items()],
        commit_message=f"Train and publish from GitHub {config['source_commit'][:12]}",
    )
    print(f"Published {commit.commit_url}")
    downloaded = Path(snapshot_download_for_check(repo_id, commit.oid, token))
    if json.loads((downloaded / "config.json").read_text())["source_commit"] != config["source_commit"]:
        raise RuntimeError("Published commit does not match the training source")


def snapshot_download_for_check(repo_id, revision, token):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, revision=revision, token=token, allow_patterns=["config.json"])


if __name__ == "__main__":
    main()
