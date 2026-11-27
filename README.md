# IMDB Sentiment Neural Network

Liu Zimeng · 26723805 · Data Engineering

[![Train and Upload to Hugging Face](https://github.com/liuzimeng222-sys/imdb-sentiment-nn/actions/workflows/train-and-upload.yml/badge.svg)](https://github.com/liuzimeng222-sys/imdb-sentiment-nn/actions/workflows/train-and-upload.yml)

Classify English movie reviews as **negative (0)** or **positive (1)** using TF-IDF and a PyTorch feedforward neural network.

## Training and deployment

Every push to `main` or `master` runs GitHub Actions to install dependencies, train the model, evaluate a held-out test set, check inference, save artifacts, and publish a complete model bundle to Hugging Face. Manual dispatch is also available in the Actions tab.

The model repository is [liuzimeng222/imdb-sentiment-nn](https://huggingface.co/liuzimeng222/imdb-sentiment-nn/tree/main).

Configure a Hugging Face write token as the GitHub repository secret **HF_TOKEN** under **Settings → Secrets and variables → Actions**. The workflow creates the model repository if needed. Subsequent model updates are handled by GitHub Actions.

## Method

- Instructor dataset: `data/imdb_balanced_10k.csv`, copied from the [course dataset directory](https://gitee.com/lundechen/data_engineering_master_2026_fall/tree/master/session-400/datasets).
- Clean HTML and whitespace, remove duplicate reviews, reject conflicting duplicate labels.
- Stratified 80/20 train/test split, seed 42.
- Fit TF-IDF exclusively on training data, with at most 10,000 unigram/bigram features.
- Neural network: linear layer with 64 hidden units, ReLU, dropout 0.3, and two output logits.
- Adam, cross-entropy loss, eight fixed epochs, batch size 256, CPU training.
- Evaluate the test set after training. No hyperparameter selection on test metrics.

The Hugging Face model card contains the latest measured accuracy and macro F1. `metrics.json` contains per-class results, the confusion matrix, majority baseline, split sizes, and training loss history. No performance numbers are claimed before a workflow has run.

## Files

```text
data/imdb_balanced_10k.csv
model/                         # created by GitHub Actions
network.py                     # shared preprocessing and neural network
train.py
predict.py
upload_to_hf.py
requirements.txt
.github/workflows/train-and-upload.yml
```

The workflow saves `model.pt`, `vectorizer.pkl`, `config.json`, and `metrics.json`. It publishes the source code and generated model card with these artifacts in one Hub commit. Config records library versions, source commit, and dataset hash.

## Predict with the deployed model

```bash
pip install -r requirements.txt
python predict.py --repo-id liuzimeng222/imdb-sentiment-nn "I loved the story and the acting."
```

For downloaded artifacts placed in `model/`, use `python predict.py "An excellent film."`.

## Limitations

Results apply to the instructor's IMDB subset and the fixed split. The model uses lexical features and may struggle with sarcasm, unfamiliar vocabulary, very short reviews, and non-English text. Confidence is an uncalibrated softmax score. Dataset provenance is preserved, and the original dataset's terms apply.
