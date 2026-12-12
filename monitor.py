"""Step 9: check whether live incidents still look like the data the model was tested on."""
import argparse
import json
import sys

import mlflow
import numpy as np
import pandas as pd

from train import CATEGORY_COLUMNS, TEST_FROM, VALID_FROM, load_data

# Alert limits
# Same threshold as app.py
THRESHOLD_DEFAULT = 0.80
PSI_LIMIT = 0.20           # above 0.2 a distribution has clearly shifted
AUTO_RATE_DROP = 0.10      # auto-assign rate may fall at most 10 points
UNSEEN_WORDS_RISE = 0.05   # unseen-word share may rise at most 5 points


def psi(reference, current):
    """Population Stability Index: how far a category mix moved. 0 = same."""
    ref = reference.value_counts(normalize=True)
    cur = current.value_counts(normalize=True)
    keys = ref.index.union(cur.index)
    r = ref.reindex(keys, fill_value=0).clip(lower=0.0001)
    c = cur.reindex(keys, fill_value=0).clip(lower=0.0001)
    return float(((c - r) * np.log(c / r)).sum())


def unseen_word_share(model, texts):
    """Share of words the model never saw in training (not in the TF-IDF vocabulary)."""
    vectorizer = model.named_steps["prepare"].named_transformers_["text"]
    vocabulary = vectorizer.vocabulary_
    tokenize = vectorizer.build_tokenizer()
    words = [w for t in texts for w in tokenize(t.lower())]
    return sum(w not in vocabulary for w in words) / max(len(words), 1)


def profile(model, df, threshold):
    """Numbers that need no true labels, so they work on live traffic."""
    features = df[["text", *CATEGORY_COLUMNS]]
    probabilities = model.predict_proba(features)
    return {
        "predicted": pd.Series(model.classes_[probabilities.argmax(axis=1)], index=df.index),
        "auto_rate": float((probabilities.max(axis=1) >= threshold).mean()),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "unseen_words": unseen_word_share(model, df["text"]),
    }


def simulate_drift(df):
    """Fake a bad month: a new product appears, with new words and a new device."""
    drifted = df.copy().reset_index(drop=True)
    hit = drifted.sample(frac=0.40, random_state=1).index
    drifted.loc[hit, "short_description"] = "Copilot Studio agent timeout in Okta workflow"
    drifted.loc[hit, "description"] = "Flowbridge connector fails after the Okta tenant migration"
    drifted.loc[hit, "configuration_item"] = "Teams Rooms Device"
    drifted["text"] = drifted[["short_description", "description"]].agg(" ".join, axis=1)
    return drifted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true", help="test with a made-up drifted batch")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_DEFAULT)
    args = parser.parse_args()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model = mlflow.sklearn.load_model("models:/incident-assignment/latest")

    data = load_data()
    # Reference: October, the month we tuned on. Current: November stands in for "live" traffic.
    reference = data[(data["created_at"] >= VALID_FROM) & (data["created_at"] < TEST_FROM)]
    current = data[data["created_at"] >= TEST_FROM]
    if args.simulate:
        current = simulate_drift(current)

    ref, cur = profile(model, reference, args.threshold), profile(model, current, args.threshold)
    checks = {
        "assigned group mix (PSI)": (psi(ref["predicted"], cur["predicted"]), PSI_LIMIT, "up"),
        "configuration_item mix (PSI)": (psi(reference["configuration_item"], current["configuration_item"]), PSI_LIMIT, "up"),
        "auto-assign rate drop": (ref["auto_rate"] - cur["auto_rate"], AUTO_RATE_DROP, "up"),
        "unseen-word rise": (cur["unseen_words"] - ref["unseen_words"], UNSEEN_WORDS_RISE, "up"),
    }

    print(f"Reference {len(reference)} incidents vs current {len(current)}"
          f"   auto-assign {ref['auto_rate']:.1%} -> {cur['auto_rate']:.1%}"
          f"   mean confidence {ref['mean_confidence']:.3f} -> {cur['mean_confidence']:.3f}")
    drifted = False
    for name, (value, limit, _) in checks.items():
        flag = value > limit
        drifted |= flag
        print(f"  {'DRIFT' if flag else 'ok   '}  {name:<30} {value:7.3f}  (limit {limit})")
    print("RESULT:", "DRIFT DETECTED - review the data and consider retraining" if drifted else "no drift")

    with open("drift_report.json", "w") as f:
        json.dump({k: {"value": v, "limit": l} for k, (v, l, _) in checks.items()} | {"drift": bool(drifted)}, f, indent=2)
    sys.exit(1 if drifted else 0)


if __name__ == "__main__":
    main()
