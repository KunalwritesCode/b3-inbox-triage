from pathlib import Path
import pandas as pd
import json
import re
import string

# Project root is the folder containing client/
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Create report folder
REPORT_DIR = PROJECT_DIR / "results"
REPORT_DIR.mkdir(exist_ok=True)

REPORT_FILE = REPORT_DIR / "data_inspection_report.txt"

# Files and their actual locations
datasets = {
    "banking77_train.csv": "data/raw",
    "banking77_test.csv": "data/raw",
    "field_a.csv": "data",
    "frozen_test.csv": "data",
    "oos_train.csv": "data",
    "oos_val.csv": "data",
}

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    for filename, folder in datasets.items():

        filepath = PROJECT_DIR / folder / filename

        report.write("\n" + "=" * 70 + "\n")
        report.write(f"DATASET: {filename}\n")
        report.write("=" * 70 + "\n")

        if not filepath.exists():
            report.write(f"FILE NOT FOUND: {filepath}\n")
            continue

        df = pd.read_csv(filepath)

        report.write(f"\nRows: {df.shape[0]}\n")
        report.write(f"Columns: {df.shape[1]}\n")

        report.write("\nColumn names:\n")
        report.write(str(df.columns.tolist()) + "\n")

        report.write("\nData types:\n")
        report.write(df.dtypes.to_string() + "\n")

        report.write("\nMissing values:\n")
        report.write(df.isna().sum().to_string() + "\n")

        report.write(f"\nDuplicate rows: {df.duplicated().sum()}\n")

        report.write("\nFirst five rows:\n")
        report.write(df.head().to_string(index=False) + "\n")

    # Inspect CLINC150 JSON dataset
    json_file = PROJECT_DIR / "data" / "raw" / "clinc150_data_full.json"

    report.write("\n" + "=" * 70 + "\n")
    report.write("DATASET: clinc150_data_full.json\n")
    report.write("=" * 70 + "\n")

    if json_file.exists():
        with open(json_file, "r", encoding="utf-8") as file:
            json_data = json.load(file)

        report.write(f"\nTop-level data type: {type(json_data).__name__}\n")

        if isinstance(json_data, dict):
            report.write(f"Top-level keys: {list(json_data.keys())}\n")

            for key, value in json_data.items():
                report.write(f"\nSection: {key}\n")
                report.write(f"Data type: {type(value).__name__}\n")

                if isinstance(value, list):
                    report.write(f"Number of records: {len(value)}\n")
                    report.write(f"First five records: {value[:5]}\n")

                elif isinstance(value, dict):
                    report.write(f"Number of keys: {len(value)}\n")
                    report.write(f"First five keys: {list(value.keys())[:5]}\n")

        elif isinstance(json_data, list):
            report.write(f"Number of records: {len(json_data)}\n")
            report.write(f"First five records: {json_data[:5]}\n")

    else:
        report.write(f"FILE NOT FOUND: {json_file}\n")

    # Count Banking77 messages by intent and official queue

    banking77_file = PROJECT_DIR / "data" / "raw" / "banking77_train.csv"
    mapping_file = PROJECT_DIR / "client" / "intent_to_queue.csv"

    banking_df = pd.read_csv(banking77_file)
    mapping_df = pd.read_csv(mapping_file)

    unmapped = set(banking_df["category"]) - set(mapping_df["intent"])
    print("Unmapped Banking77 intents:", sorted(unmapped))

    intent_counts = (
        banking_df["category"]
        .value_counts()
        .rename_axis("intent")
        .reset_index(name="message_count")
    )

    intent_counts = intent_counts.merge(
        mapping_df,
        on="intent",
        how="left"
    )

    report.write("\n" + "=" * 70 + "\n")
    report.write("BANKING77 TRAINING: MESSAGE COUNTS BY INTENT\n")
    report.write("=" * 70 + "\n")
    report.write(intent_counts.to_string(index=False) + "\n")

    queue_counts = (
        intent_counts.groupby("queue")["message_count"]
        .sum()
        .sort_values(ascending=False)
    )

    report.write("\n" + "=" * 70 + "\n")
    report.write("BANKING77 TRAINING: MESSAGE COUNTS BY QUEUE\n")
    report.write("=" * 70 + "\n")
    report.write(queue_counts.to_string() + "\n")

    report.write("\nFIVE SMALLEST INTENTS:\n")
    report.write(
        intent_counts.sort_values("message_count")
        .head(5)
        .to_string(index=False) + "\n"
    )

    report.write("\nFIVE LARGEST INTENTS:\n")
    report.write(
        intent_counts.sort_values("message_count", ascending=False)
        .head(5)
        .to_string(index=False) + "\n"
    )

    # Frozen test queue distribution
    frozen_test_file = PROJECT_DIR / "data" / "frozen_test.csv"
    frozen_df = pd.read_csv(frozen_test_file)

    frozen_queue_counts = frozen_df["queue"].value_counts().sort_index()

    report.write("\n" + "=" * 70 + "\n")
    report.write("FROZEN TEST: MESSAGE COUNTS BY QUEUE\n")
    report.write("=" * 70 + "\n")
    report.write(frozen_queue_counts.to_string() + "\n")

    # Compare training and frozen test queue distributions
    train_queue_counts = intent_counts.groupby("queue")["message_count"].sum()

    comparison = pd.DataFrame({
        "training_count": train_queue_counts,
        "frozen_test_count": frozen_queue_counts
    }).fillna(0).astype(int)

    comparison["training_pct"] = (
        comparison["training_count"] / len(banking_df) * 100
    ).round(2)

    comparison["frozen_test_pct"] = (
        comparison["frozen_test_count"] / len(frozen_df) * 100
    ).round(2)

    report.write("\nQUEUE MIX: TRAINING VS FROZEN TEST\n")
    report.write(comparison.to_string() + "\n")

print(f"Inspection complete. Report saved to: {REPORT_FILE}")


# Message length analysis for Banking77 training data
train_path = PROJECT_DIR / "data" / "raw" / "banking77_train.csv"
train_df = pd.read_csv(train_path)

train_df["word_count"] = train_df["text"].fillna("").apply(
    lambda message: len(str(message).split())
)

length_stats = train_df["word_count"].describe(
    percentiles=[0.95]
)

with open(REPORT_FILE, "a", encoding="utf-8") as report:
    report.write("\n\nMESSAGE LENGTH ANALYSIS\n")
    report.write("=======================\n")
    report.write(f"Shortest message: {train_df['word_count'].min()} words\n")
    report.write(f"Median message: {train_df['word_count'].median()} words\n")
    report.write(
        f"95th percentile: {length_stats['95%']} words\n"
    )
    report.write(f"Longest message: {train_df['word_count'].max()} words\n")

    shortest = train_df.nsmallest(5, "word_count")
    longest = train_df.nlargest(5, "word_count")

    report.write("\nFIVE SHORTEST MESSAGES\n")
    for _, row in shortest.iterrows():
        report.write(
            f"{row['word_count']} words | {row['category']} | {row['text']}\n"
        )

    report.write("\nFIVE LONGEST MESSAGES\n")
    for _, row in longest.iterrows():
        report.write(
            f"{row['word_count']} words | {row['category']} | {row['text']}\n"
        )


# Repeated messages and conflicting labels analysis

def normalize_text(message):
    message = str(message).lower()
    message = message.translate(str.maketrans("", "", string.punctuation))
    message = re.sub(r"\s+", " ", message).strip()
    return message

train_path = PROJECT_DIR / "data" / "raw" / "banking77_train.csv"
repeat_df = pd.read_csv(train_path)

repeat_df["normalized_text"] = repeat_df["text"].fillna("").apply(normalize_text)

# Count messages that repeat after normalization
repeated_rows = repeat_df[
    repeat_df.duplicated(subset="normalized_text", keep=False)
]

# Find messages associated with more than one intent
intent_counts_per_text = (
    repeat_df.groupby("normalized_text")["category"].nunique()
)

conflicting_texts = intent_counts_per_text[
    intent_counts_per_text > 1
]

with open(REPORT_FILE, "a", encoding="utf-8") as report:
    report.write("\n\nREPEATED MESSAGES AND CONFLICTING LABELS\n")
    report.write("========================================\n")
    report.write(
        "Normalization: lowercase, remove punctuation, "
        "collapse repeated spaces, trim leading/trailing spaces.\n"
    )
    report.write(
        f"Rows belonging to repeated message groups: {len(repeated_rows)}\n"
    )
    report.write(
        f"Unique normalized messages that repeat: "
        f"{repeated_rows['normalized_text'].nunique()}\n"
    )
    report.write(
        f"Messages with conflicting intents: {len(conflicting_texts)}\n"
    )

    if len(conflicting_texts) > 0:
        report.write("\nCONFLICTING MESSAGE EXAMPLES\n")
        for normalized_text in conflicting_texts.index[:20]:
            examples = repeat_df[
                repeat_df["normalized_text"] == normalized_text
            ]
            report.write(
                f"{normalized_text} | "
                f"{examples['category'].unique().tolist()}\n"
            )

