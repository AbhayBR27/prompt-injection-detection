import json
import os
import re
import sys
import threading
import time
import unicodedata
from datasets import load_dataset
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

MODEL_PATH = "firewall_model.joblib"
META_PATH = "model_metadata.json"


def clean_prompt(text: str, max_chars: int = 8000) -> str:
  if not isinstance(text, str):
    return ""
  text = unicodedata.normalize("NFKC", text)
  text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
  text = re.sub(r"[ \t]+", " ", text).strip()
  return text[:max_chars]


def run_with_live_timer(step_name, func, *args, **kwargs):
  stop_event = threading.Event()
  t0 = time.perf_counter()

  def _tick():
    while not stop_event.is_set():
      elapsed = time.perf_counter() - t0
      mins, secs = divmod(elapsed, 60)
      sys.stdout.write(
          f"\r[{step_name}] Elapsed: {int(mins):02d}m {secs:05.2f}s"
      )
      sys.stdout.flush()
      time.sleep(0.1)

  t = threading.Thread(target=_tick, daemon=True)
  t.start()
  try:
    return func(*args, **kwargs)
  finally:
    stop_event.set()
    t.join()
    total = time.perf_counter() - t0
    mins, secs = divmod(total, 60)
    print(f"\r[{step_name}] Done in {int(mins):02d}m {secs:05.2f}s!          ")


def load_hlyn_dataset(local_file=None):
  if local_file:
    if local_file.endswith(".parquet"):
      return pd.read_parquet(local_file)[["text", "label"]]
    return pd.read_csv(local_file)[["text", "label"]]

  ds = load_dataset(
      "hlyn-labs/prompt-injection-judge-deberta-dataset", split="train"
  )
  return ds.to_pandas()[["text", "label"]]


def train_and_save(local_file=None, model_path=MODEL_PATH):
  start_time = time.perf_counter()
  print("Loading and cleaning dataset...")
  df = load_hlyn_dataset(local_file)

  df.dropna(subset=["text", "label"], inplace=True)
  df["text"] = df["text"].apply(clean_prompt)
  df["label"] = df["label"].astype(int)
  df = df[df["text"].str.len() > 0].drop_duplicates(subset=["text"])

  # 90% Train / 10% Validation split
  X_train, X_val, y_train, y_val = train_test_split(
      df["text"],
      df["label"],
      test_size=0.10,
      random_state=42,
      stratify=df["label"],
  )

  vectorizer = FeatureUnion([
      (
          "word",
          TfidfVectorizer(
              ngram_range=(1, 3),
              max_features=50000,
              min_df=3,
              sublinear_tf=True,
              dtype=np.float32,
          ),
      ),
      (
          "char",
          TfidfVectorizer(
              analyzer="char_wb",
              ngram_range=(3, 5),
              max_features=50000,
              min_df=5,
              sublinear_tf=True,
              dtype=np.float32,
          ),
      ),
  ])

  clf = SGDClassifier(
      loss="log_loss",
      penalty="l2",
      alpha=1e-5,
      max_iter=15,
      tol=1e-3,
      random_state=42,
      n_jobs=-1,
  )

  pipeline = Pipeline([("features", vectorizer), ("clf", clf)])

  # --- REAL-TIME TRAINING TIMER GOES HERE ---
  print(f"Training model on {len(X_train):,} prompts...")
  X_train_vec = run_with_live_timer(
      "1/2 TF-IDF Vectorization",
      pipeline.named_steps["features"].fit_transform,
      X_train,
  )
  run_with_live_timer(
      "2/2 Classifier Training",
      pipeline.named_steps["clf"].fit,
      X_train_vec,
      y_train,
  )

  # --- Post-Training Validation ---
  print(f"\nValidating on {len(X_val):,} held-out prompts...")
  val_probs = pipeline.predict_proba(X_val)[:, 1]
  val_preds = (val_probs >= 0.5).astype(int)

  metrics = {
      "train_samples": int(len(X_train)),
      "val_samples": int(len(X_val)),
      "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
      "precision": round(float(precision_score(y_val, val_preds)), 4),
      "recall": round(float(recall_score(y_val, val_preds)), 4),
      "f1_score": round(float(f1_score(y_val, val_preds)), 4),
      "training_time_sec": round(time.perf_counter() - start_time, 2),
  }

  print("\n--- Validation Results ---")
  print(
      classification_report(
          y_val, val_preds, target_names=["BENIGN (0)", "INJECTION (1)"]
      )
  )
  print(f"ROC-AUC Score: {metrics['roc_auc']}")

  # --- Store Model & Metadata ---
  joblib.dump(pipeline, model_path, compress=3)
  with open(META_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

  size_mb = os.path.getsize(model_path) / (1024 * 1024)
  print(
      f"\nModel saved to '{model_path}' ({size_mb:.2f} MB) in"
      f" {metrics['training_time_sec']}s."
  )


if __name__ == "__main__":
  train_and_save(local_file=r"F:\PROJECTS\Machine Learning\Prompt Injection detection\model_training\hackaprompt.csv")
