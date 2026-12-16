"""Jev's labelled JSONL as a FunASR map-style dataset."""
from itertools import chain


def load_rows(path, expected_split=None):
    from qwen_audio_jev.data import load_examples

    try:
        rows = load_examples(path, training=expected_split == "train")
    except (AttributeError, EOFError) as error:
        raise ValueError(f"{path}: invalid JSONL record or truncated audio: {error}") from error
    if expected_split is not None:
        for row in rows:
            if row["split"] != expected_split:
                raise ValueError(f"{path}: example {row['id']!r} requires split={expected_split}")
    return rows


class JevDataset:
    def __init__(self, path, is_training, **kwargs):
        self.rows = load_rows(path, "train" if is_training else "validation")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    @staticmethod
    def collator(rows):
        return {"rows": rows}


def load_manifests(train_path, validation_path, *, variant=None, trainable="heads"):
    """Read validated training and validation datasets and their active training heads."""
    train = JevDataset(train_path, is_training=True)
    validation = JevDataset(validation_path, is_training=False)
    if variant is not None:
        from qwen_audio_jev.variants import JEV_TINY, normalize_variant

        if normalize_variant(variant) != JEV_TINY:
            for row in chain(train, validation):
                if row["request"].get("streaming"):
                    raise ValueError(f"{row['split']} example {row['id']!r} requires streaming-trained Tiny")
    train_ids = {row["id"] for row in train}
    overlap = next((row["id"] for row in validation if row["id"] in train_ids), None)
    if overlap is not None:
        raise ValueError(f"ID {overlap!r} occurs in both training and validation")
    heads = {row["request"]["task"] for row in train}
    if trainable == "heads":
        # With the shared layers frozen, an unrelated validation loss cannot
        # distinguish checkpoints, even when the training loss is improving.
        validation_heads = {row["request"]["task"] for row in validation}
        if heads.isdisjoint(validation_heads):
            raise ValueError(
                f"--trainable heads updates {sorted(heads)}, but validation uses only frozen "
                f"heads {sorted(validation_heads)}. Include a trained head in validation."
            )
    return train, validation, sorted(heads)


def validate_manifests(train_path, validation_path, *, variant=None, trainable="heads"):
    return load_manifests(train_path, validation_path, variant=variant, trainable=trainable)[2]
