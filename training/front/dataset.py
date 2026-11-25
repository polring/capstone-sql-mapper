"""Front-model splits, memorization sample and BIO label examples (#16)."""

from array import array
from collections import Counter
import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.front.bio import AlignmentError, align, label_name, to_labels
from src.front.predict import first_label_position, label_sequence
from training.back.dataset import IGNORE, PairDataset, collate_pairs, read_pairs, validate_pairs  # noqa: F401

TRAIN_FILE = "front_train.json"
VALIDATION_FILE = "front_validation.json"


def source_sql(row) -> str:
    return row.get("id", "").split(".", 1)[0]


def overfit_pairs(rows: list[dict], count: int, seed: int) -> list[dict]:
    """Distinct targets spread over source SQLs. Prefer concise examples to keep the smoke test inexpensive."""
    candidates = list(rows)
    random.Random(seed).shuffle(candidates)
    candidates.sort(key=lambda r: len(r["input"]) + len(r["output"]))
    by_source = {}
    seen = set()
    for row in candidates:
        if row["output"] not in seen:
            by_source.setdefault(source_sql(row), []).append(row)
            seen.add(row["output"])
    if len(seen) < count:
        raise ValueError(f"need {count} distinct target sentences in the training split")
    # Take one sentence per source SQL in turn so the sample covers as many SQL shapes as possible.
    queues = list(by_source.values())
    selected = []
    while len(selected) < count:
        for queue in queues:
            if queue and len(selected) < count:
                selected.append(queue.pop(0))
    return selected


def align_rows(rows, vocabulary):
    """Return (aligned, skipped): (row, spans) for every row whose sentence fits its question, and why others not."""
    aligned, skipped = [], Counter()
    for row in rows:
        try:
            spans, _ = align(row["input"], row["output"], vocabulary, row.get("values"))
        except AlignmentError as error:
            skipped[error.kind] += 1
            continue
        aligned.append((row, spans))
    return aligned, skipped


def label_inventory(aligned):
    """Tag labels (value tags without #n) seen in the aligned rows."""
    return sorted({label_name(tag) for _, spans in aligned for _, _, tag in spans})


class LabelDataset(Dataset):
    """BOS question SEP question, with the label of each question token as the target at its copy.

    A row whose spans do not end on token boundaries is skipped and counted in skipped.
    """

    def __init__(self, aligned, tokenizer):
        tokens, targets = array("i"), array("i")
        self.ends = array("Q", [0])
        self.rows = []
        self.skipped = Counter()
        self.max_length = 0
        for row, spans in aligned:
            try:
                ids, labels = to_labels(tokenizer, row["input"], row["output"], spans=spans)
                label_ids = tokenizer.encode_labels(labels)
            except AlignmentError as error:
                self.skipped[error.kind] += 1
                continue
            sequence = label_sequence(tokenizer, ids)
            tokens.extend(sequence)
            targets.extend([IGNORE] * first_label_position(ids))
            targets.extend(label_ids)
            self.max_length = max(self.max_length, len(sequence))
            self.ends.append(len(tokens))
            self.rows.append(row)
        self.tokens = torch.frombuffer(tokens, dtype=torch.int32) if tokens else torch.empty(0, dtype=torch.int32)
        self.targets = torch.frombuffer(targets, dtype=torch.int32) if targets else torch.empty(0, dtype=torch.int32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        start, end = self.ends[index], self.ends[index + 1]
        return self.tokens[start:end], self.targets[start:end]


def collate_labels(samples, pad_id):
    """Unshifted: the target at a position is the label of the token at that position."""
    sequences, targets = zip(*samples)
    inputs = pad_sequence(sequences, batch_first=True, padding_value=pad_id).long()
    labels = pad_sequence(targets, batch_first=True, padding_value=IGNORE).long()
    return inputs, labels
