import pandas as pd
import re

PROJECT_DIR = __import__("pathlib").Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_DIR / "data" / "splits" / "train.csv"
TEST_FILE = PROJECT_DIR / "data" / "frozen_test.csv"


def normalize_for_leak_check(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

train_df["normalized_text"] = (
    train_df["text"].fillna("").apply(normalize_for_leak_check)
)

test_df["normalized_text"] = (
    test_df["text"].fillna("").apply(normalize_for_leak_check)
)

overlap = train_df.merge(
    test_df,
    on="normalized_text",
    how="inner",
    suffixes=("_train", "_test")
)

print("\nTRAINING / FROZEN TEST OVERLAP")
print("--------------------------------")
print(f"Overlapping rows: {len(overlap)}")
print("\nOVERLAPPING MESSAGES AND LABELS")

columns_to_show = [
    column for column in [
        "text_train",
        "category_train",
        "queue_train",
        "text_test",
        "category_test",
        "queue_test",
    ]
    if column in overlap.columns
]

print(overlap[columns_to_show].to_string(index=False))