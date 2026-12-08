
import pandas as pd
import re
import string

from sklearn.model_selection import StratifiedGroupKFold

from settings import (
    BANKING77_TRAIN,
    INTENT_QUEUE_MAP,
    RANDOM_SEED,
    SPLIT_DIR,
    TRAIN_OUTPUT,
    VALIDATION_OUTPUT
)

def load_training_data():
    """Load the original Banking77 training messages."""
    if not BANKING77_TRAIN.exists():
        raise FileNotFoundError(
            f"Training data not found: {BANKING77_TRAIN}"
        )

    df = pd.read_csv(BANKING77_TRAIN)

    required_columns = {"text", "category"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Banking77 training file must contain text and category columns."
        )

    return df


def load_queue_mapping():
    """Load the client's official intent-to-queue mapping."""
    if not INTENT_QUEUE_MAP.exists():
        raise FileNotFoundError(
            f"Queue mapping not found: {INTENT_QUEUE_MAP}"
        )

    mapping_df = pd.read_csv(INTENT_QUEUE_MAP)

    required_columns = {"intent", "queue"}
    if not required_columns.issubset(mapping_df.columns):
        raise ValueError(
            "Mapping file must contain intent and queue columns."
        )

    if mapping_df["intent"].duplicated().any():
        raise ValueError("The mapping file contains duplicate intents.")

    return dict(zip(mapping_df["intent"], mapping_df["queue"]))


def apply_queue_mapping(df, queue_mapping):
    """Add the official bank queue to every Banking77 message."""
    df = df.copy()

    df["queue"] = df["category"].map(queue_mapping)

    unmapped = df[df["queue"].isna()]["category"].unique()

    if len(unmapped) > 0:
        raise ValueError(
            f"These intents have no official queue mapping: {unmapped.tolist()}"
        )

    return df


def normalize_text(text):
    """Lowercase text, remove punctuation, and standardise spaces."""
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    return text


def add_message_ids(df):
    """Assign a unique ID to every message."""
    df = df.copy()
    df.insert(0, "id", [f"b77_{i:05d}" for i in range(len(df))])
    return df



def add_normalized_text(df):
    """Create a normalised version of every message."""
    df = df.copy()
    df["normalized_text"] = df["text"].fillna("").apply(normalize_text)
    return df


def check_repeated_messages(df):
    """Report repeated normalised messages."""
    repeated = df[df.duplicated(
        subset="normalized_text",
        keep=False
    )]

    print("\nREPEATED MESSAGE CHECK")
    print("----------------------")
    print(f"Total training rows: {len(df)}")
    print(f"Rows in repeated-message groups: {len(repeated)}")
    print(
        "Unique normalised messages that repeat: "
        f"{repeated['normalized_text'].nunique()}"
    )

    return repeated


def normalize_for_leak_check(text):
    """Match the normalisation used by client/accept.py."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def create_train_validation_split(df):
    """Create a reproducible, stratified split without duplicate leakage."""
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    groups = df["text"].fillna("").apply(normalize_for_leak_check)

    train_indices, validation_indices = next(
        splitter.split(
            df,
            y=df["queue"],
            groups=groups
        )
    )

    train_df = df.iloc[train_indices].copy()
    validation_df = df.iloc[validation_indices].copy()

    train_groups = set(
        train_df["text"].fillna("").apply(normalize_for_leak_check)
    )
    validation_groups = set(
        validation_df["text"].fillna("").apply(normalize_for_leak_check)
    )

    overlap = train_groups.intersection(validation_groups)

    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} overlapping messages."
        )

    print("\nLEAKAGE CHECK")
    print("-------------")
    print("Training-validation text overlap: 0")

    return train_df, validation_df


def save_splits(train_df, validation_df):
    """Save the training and validation datasets."""
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    output_columns = ["id", "text", "category", "queue"]

    train_df[output_columns].to_csv(TRAIN_OUTPUT, index=False)
    validation_df[output_columns].to_csv(VALIDATION_OUTPUT, index=False)

    print("\nSPLIT FILES SAVED")
    print("-----------------")
    print(f"Training file: {TRAIN_OUTPUT}")
    print(f"Validation file: {VALIDATION_OUTPUT}")
    print(f"Training rows: {len(train_df)}")
    print(f"Validation rows: {len(validation_df)}")
    print(f"Total rows: {len(train_df) + len(validation_df)}")


def main():
    """Run the complete data preparation and splitting pipeline."""
    print("Loading Banking77 training data...")
    df = load_training_data()

    print("Loading official queue mapping...")
    queue_mapping = load_queue_mapping()

    print("Applying queue mapping...")
    df = apply_queue_mapping(df, queue_mapping)

    print("Adding unique message IDs...")
    df = add_message_ids(df)

    print("Normalising messages...")
    df = add_normalized_text(df)

    print("Checking repeated messages...")
    check_repeated_messages(df)

    print("Creating training and validation split...")
    train_df, validation_df = create_train_validation_split(df)

    print("Saving split files...")
    save_splits(train_df, validation_df)


if __name__ == "__main__":
    main()

