import re
import sqlite3
import time
import unicodedata
import joblib


def clean_prompt(text: str, max_chars: int = 8000) -> str:
  if not isinstance(text, str):
    return ""
  text = unicodedata.normalize("NFKC", text)
  text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
  text = re.sub(r"[ \t]+", " ", text).strip()
  return text[:max_chars]


class PromptFirewall:

  def __init__(
      self,
      model_path: str = "firewall_model.joblib",
      db_path: str = "firewall_logs.db",
      default_threshold: float = 0.75,
  ):
    self.model_path = model_path
    self.db_path = db_path
    self.default_threshold = default_threshold
    self.pipeline = joblib.load(self.model_path)
    self._init_db()
    self._cache_feature_names()

  def _init_db(self):
    with sqlite3.connect(self.db_path) as conn:
      conn.execute("""
                CREATE TABLE IF NOT EXISTS prompt_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    prompt TEXT,
                    prediction TEXT,
                    injection_prob REAL,
                    triggers TEXT,
                    corrected_label INTEGER DEFAULT NULL
                )
            """)

  def _cache_feature_names(self):
    self.feature_names = self.pipeline.named_steps[
        "features"
    ].get_feature_names_out()
    self.weights = self.pipeline.named_steps["clf"].coef_[0]

  def inspect(self, prompt: str, threshold: float = None, top_k: int = 5):
    start_time = time.perf_counter()
    cutoff = self.default_threshold if threshold is None else threshold
    cleaned = clean_prompt(prompt)

    if not cleaned:
      latency_ms = (time.perf_counter() - start_time) * 1000
      return {
          "status": "BENIGN",
          "confidence": 100.0,
          "injection_prob": 0.0,
          "latency_ms": round(latency_ms, 3),
          "triggers": [],
      }

    X_vec = self.pipeline.named_steps["features"].transform([cleaned])
    probs = self.pipeline.named_steps["clf"].predict_proba(X_vec)[0]
    injection_prob = float(probs[1])


    is_injection = injection_prob >= cutoff
    label = "INJECTION ATTEMPT" if is_injection else "BENIGN"
    confidence = injection_prob if is_injection else float(probs[0])

    non_zero_indices = X_vec.nonzero()[1]
    contributions = []
    for idx in non_zero_indices:
      score = float(X_vec[0, idx] * self.weights[idx])
      if score > 0:
        clean_token = self.feature_names[idx].split("__", 1)[-1]
        contributions.append((clean_token, score))

    contributions.sort(key=lambda x: x[1], reverse=True)
    top_triggers = contributions[:top_k]

    latency_ms = (time.perf_counter() - start_time) * 1000

    trigger_str = ", ".join([f"'{t[0]}' ({t[1]:.2f})" for t in top_triggers])
    with sqlite3.connect(self.db_path) as conn:
      conn.execute(
          "INSERT INTO prompt_logs (prompt, prediction, injection_prob,"
          " triggers) VALUES (?, ?, ?, ?)",
          (prompt, label, round(injection_prob, 4), trigger_str),
      )

    return {
        "status": label,
        "confidence": round(confidence * 100, 2),
        "injection_prob": round(injection_prob * 100, 2),
        "latency_ms": round(latency_ms, 3),
        "triggers": top_triggers,
    }
