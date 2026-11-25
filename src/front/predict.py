"""BIO front model (#16): one forward pass over BOS question SEP question labels every question token.

The second copy of the question is where the labels are read: each of its tokens sees the whole first copy,
so a label depends on the full question even though the decoder is causal. No label is fed back, so the
output always has exactly one label per question token and needs no generation loop.
"""

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from .bio import from_labels


@dataclass(frozen=True)
class LabelPrediction:
    labels: list
    sentence: str


def label_sequence(tokenizer, question_ids):
    """Model input for one question: BOS question SEP question."""
    return [tokenizer.bos_id, *question_ids, tokenizer.sep_id, *question_ids]


def first_label_position(question_ids):
    return len(question_ids) + 2


@torch.inference_mode()
def predict_labels(model, tokenizer, questions, *, device=None):
    """Greedy labels per question token; CONTINUE is only allowed right after a tag label or CONTINUE."""
    if isinstance(questions, str):
        raise TypeError("pass a sequence of questions, not a single string")
    if not questions:
        return []
    device = device or next(model.parameters()).device
    encoded = [tokenizer.encode_question(question) for question in questions]
    sequences = [torch.tensor(label_sequence(tokenizer, ids), dtype=torch.long) for ids in encoded]
    if max(len(sequence) for sequence in sequences) > model.config.context_length:
        raise ValueError("question with BOS/SEP and its labeled copy exceeds model context")
    batch = pad_sequence(sequences, batch_first=True, padding_value=tokenizer.pad_id).to(device)
    original_mode = model.training
    model.eval()
    try:
        logits = model(batch, compact=True).float()  # classes follow tokenizer.labels
    finally:
        model.train(original_mode)
    keep, continue_ = tokenizer.labels.index(tokenizer.KEEP), tokenizer.labels.index(tokenizer.CONTINUE)
    longest = max(len(ids) for ids in encoded)
    offsets = torch.tensor([first_label_position(ids) for ids in encoded], device=device)
    rows = torch.arange(len(encoded), device=device)
    previous = torch.full((len(encoded),), keep, device=device)
    chosen = []
    for index in range(longest):
        step = logits[rows, (offsets + index).clamp(max=batch.shape[1] - 1)]
        step[:, continue_] = torch.where(previous == keep, float("-inf"), step[:, continue_])
        previous = step.argmax(dim=-1)
        chosen.append(previous)
    chosen = torch.stack(chosen, dim=1).tolist()
    results = []
    for question, ids, classes in zip(questions, encoded, chosen):
        labels = [tokenizer.labels[c] for c in classes[:len(ids)]]
        results.append(LabelPrediction(labels, from_labels(tokenizer, question, labels)))
    return results
