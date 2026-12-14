"""Text-plus-layout logistic baseline for FUNSD's question/answer entity tags."""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset
from seqeval.metrics import f1_score, precision_score, recall_score
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression


def token_features(words: list[str], boxes: list[list[int]]) -> list[dict[str, object]]:
    features = []
    for index, (word, box) in enumerate(zip(words, boxes)):
        previous = words[index - 1].lower() if index else "<BOS>"
        following = words[index + 1].lower() if index + 1 < len(words) else "<EOS>"
        features.append({
            "word.lower": word.casefold(),
            "word.prefix2": word[:2].casefold(),
            "word.suffix3": word[-3:].casefold(),
            "word.isupper": word.isupper(),
            "word.istitle": word.istitle(),
            "word.isdigit": word.isdigit(),
            "word.hasdigit": any(char.isdigit() for char in word),
            "word.length": min(len(word), 20),
            "prev.lower": previous,
            "next.lower": following,
            "box.x_bin": min(box[0] // 100, 9),
            "box.y_bin": min(box[1] // 100, 9),
            "box.width_bin": min(max((box[2] - box[0]) // 50, 0), 9),
        })
    return features


def main() -> None:
    dataset = load_dataset("nielsr/funsd-layoutlmv3")
    label_names = dataset["train"].features["ner_tags"].feature.names
    vectorizer = DictVectorizer(sparse=True)
    x_train_docs = [token_features(row["tokens"], row["bboxes"]) for row in dataset["train"]]
    x_test_docs = [token_features(row["tokens"], row["bboxes"]) for row in dataset["test"]]
    x_train = vectorizer.fit_transform([item for doc in x_train_docs for item in doc])
    y_train = [tag for row in dataset["train"] for tag in row["ner_tags"]]
    x_test = vectorizer.transform([item for doc in x_test_docs for item in doc])
    classifier = LogisticRegression(max_iter=1000, tol=1e-3, class_weight="balanced", solver="lbfgs")
    classifier.fit(x_train, y_train)
    flat_predictions = classifier.predict(x_test).tolist()
    true_sequences, pred_sequences = [], []
    offset = 0
    for row in dataset["test"]:
        length = len(row["ner_tags"])
        true_sequences.append([label_names[tag] for tag in row["ner_tags"]])
        pred_sequences.append([label_names[tag] for tag in flat_predictions[offset : offset + length]])
        offset += length
    metrics = {
        "dataset": "nielsr/funsd-layoutlmv3",
        "model": "LogisticRegression(text + neighboring token + 2D bins)",
        "train_documents": len(dataset["train"]),
        "test_documents": len(dataset["test"]),
        "iterations": classifier.n_iter_.tolist(),
        "entity_precision": precision_score(true_sequences, pred_sequences),
        "entity_recall": recall_score(true_sequences, pred_sequences),
        "entity_f1": f1_score(true_sequences, pred_sequences),
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
