import os
from datasets import load_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ds = load_dataset(
    "hlyn-labs/prompt-injection-judge-deberta-dataset",
    split="train",
    token=os.getenv("HF_TOKEN"),
)
benign_ds = ds.filter(lambda row: int(row["label"]) == 0)
benign_ds.to_csv(os.path.join(BASE_DIR, "normal_prompts.csv"), index=False)