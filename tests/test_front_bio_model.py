"""BIO-label front model (#16): label tokenizer, training examples, constrained decoding, GGUF and training run."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.back.config import ModelConfig
from src.back.model import BackModel
from src.front import bio
from src.front.gguf import load_gguf
from src.front.predict import first_label_position, predict_labels
from src.front.tokenizer import FrontLabelTokenizer, FrontTokenizer, tokenizer_from_dict
from training.front.dataset import IGNORE, LabelDataset, align_rows, collate_labels, label_inventory
from training.front.evaluate import label_spans, score_labels
from training.front.export_gguf import write_gguf
from training.front import train

VOCABULARY = bio.load_vocabulary()
ROWS = [
    {"id": f"{root}.1.1.{child}", "input": question, "output": sentence, "values": values}
    for root, (question, sentence, values) in enumerate([
        ("show the price of items.", "show the {items.price, numeric} of <items>.", {}),
        ("show the cost of products.", "show the {items.price, numeric} of <items>.", {}),
        ("list buyers with a price above 30.", "list <customers> with a <items.price, numeric> above "
         "[items.price, numeric, #1].", {"[items.price, numeric, #1]": {"text": "30", "db_value": 30}}),
        ("show all information of clients.", "show {*} of <customers>.", {}),
    ], 1)
    for child in (1, 2)
]


def tokenizer():
    aligned, _ = align_rows(ROWS, VOCABULARY)
    return FrontLabelTokenizer.fit((row["input"] for row in ROWS), label_inventory(aligned), vocab_size=512)


def model(tok, seed=0):
    torch.manual_seed(seed)
    config = ModelConfig(vocab_size=tok.vocab_size, d_model=32, num_layers=1, num_heads=2, ffn_dim=64,
                         context_length=128, dropout=0.0)
    return BackModel(config, tok.output_ids).eval()


class FixedLogits(torch.nn.Module):
    """Stands in for the decoder: every position prefers the given label class."""

    def __init__(self, tok, preferred):
        super().__init__()
        self.config = ModelConfig(vocab_size=tok.vocab_size, context_length=128)
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.classes, self.preferred = len(tok.labels), preferred

    def forward(self, ids, compact=False):
        logits = torch.zeros(*ids.shape, self.classes)
        logits[..., self.preferred] = 5.0
        logits[..., 0] = 1.0  # KEEP is the runner-up
        return logits


class LabelTokenizerTest(unittest.TestCase):
    def test_labels_follow_the_merges_and_round_trip(self):
        tok = tokenizer()
        self.assertEqual(tok.labels[:2], ("KEEP", "CONTINUE"))
        self.assertEqual(tok.output_ids[0], tok.merge_base + len(tok.merges))
        self.assertLessEqual(tok.output_ids[-1], tok.vocab_size - 1)
        restored = tokenizer_from_dict(json.loads(json.dumps(tok.to_dict())))
        self.assertIsInstance(restored, FrontLabelTokenizer)
        self.assertEqual(restored.to_dict(), tok.to_dict())
        self.assertEqual(tok.decode_labels(tok.encode_labels(["KEEP", "<items>"])), ["KEEP", "<items>"])
        with self.assertRaisesRegex(ValueError, "label set"):
            tok.encode_labels(["<orders>"])
        self.assertIs(type(tokenizer_from_dict(FrontTokenizer(512, ["items"], []).to_dict())), FrontTokenizer)


class LabelDatasetTest(unittest.TestCase):
    def test_question_copy_carries_unshifted_label_targets(self):
        tok = tokenizer()
        aligned, skipped = align_rows(ROWS, VOCABULARY)
        self.assertFalse(skipped)
        dataset = LabelDataset(aligned, tok)
        inputs, targets = collate_labels([dataset[0], dataset[2]], pad_id=tok.pad_id)
        question = tok.encode_question(ROWS[0]["input"])
        start = first_label_position(question)
        self.assertEqual(inputs[0, :2 * len(question) + 2].tolist(),
                         [tok.bos_id, *question, tok.sep_id, *question])
        _, labels = bio.to_labels(tok, ROWS[0]["input"], ROWS[0]["output"], vocabulary=VOCABULARY)
        self.assertTrue((targets[0, :start] == IGNORE).all())
        self.assertEqual(targets[0, start:start + len(question)].tolist(), tok.encode_labels(labels))
        self.assertTrue((targets[0, start + len(question):] == IGNORE).all())  # padding

    def test_rows_that_do_not_align_are_counted(self):
        _, skipped = align_rows([{**ROWS[0], "input": "something else entirely."}], VOCABULARY)
        self.assertEqual(dict(skipped), {"text differs": 1})


class DecodingTest(unittest.TestCase):
    def test_continue_never_starts_a_span(self):
        tok = tokenizer()
        result, = predict_labels(FixedLogits(tok, tok.labels.index("CONTINUE")), tok, ["show items."])
        self.assertEqual(result.labels, ["KEEP"] * len(tok.encode_question("show items.")))
        self.assertEqual(result.sentence, "show items.")

    def test_one_label_per_token_in_a_padded_batch(self):
        tok = tokenizer()
        questions = ["show items.", "show the cost of products with a price above 30."]
        for question, result in zip(questions, predict_labels(model(tok), tok, questions)):
            self.assertEqual(len(result.labels), len(tok.encode_question(question)))
            self.assertEqual(result.sentence, bio.from_labels(tok, question, result.labels))

    def test_label_spans_and_scores(self):
        self.assertEqual(label_spans(["KEEP", "<items>", "CONTINUE", "KEEP", "{*}", "<items>"]),
                         {(1, 3, "<items>"), (4, 5, "{*}"), (5, 6, "<items>")})
        tok = tokenizer()
        scores, predictions = score_labels(model(tok), tok, ROWS[:2], device="cpu", batch_size=1,
                                           vocabulary=VOCABULARY, with_predictions=True)
        self.assertEqual(scores["total"], 2)
        self.assertEqual(scores["rows_without_gold_labels"], 0)
        self.assertEqual(len(predictions[0]["labels"]), len(predictions[0]["gold_labels"]))


class GgufTest(unittest.TestCase):
    def test_bio_model_survives_export(self):
        tok = tokenizer()
        original = model(tok, seed=3)
        questions = [row["input"] for row in ROWS]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "front.gguf"
            write_gguf(original, tok, path)
            loaded, loaded_tok = load_gguf(path)
        self.assertEqual(loaded_tok.to_dict(), tok.to_dict())
        self.assertEqual([r.labels for r in predict_labels(loaded, loaded_tok, questions)],
                         [r.labels for r in predict_labels(original, tok, questions)])


class TrainingRunTest(unittest.TestCase):
    def test_one_epoch_writes_checkpoint_history_and_tensorboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for split in ("train", "validation"):
                (tmp / f"natural_questions_front_{split}.json").write_text(json.dumps(ROWS), encoding="utf-8")
            options = {"model_config": {"vocab_size": 512, "d_model": 32, "num_layers": 1, "num_heads": 2,
                                        "ffn_dim": 64, "context_length": 128},
                       "train_config": {"batch_size": 4, "accumulation_steps": 1, "epochs": 1, "precision": "fp32"}}
            (tmp / "options.json").write_text(json.dumps(options), encoding="utf-8")
            train.main(["--config", str(tmp / "options.json"), "--train-file",
                        str(tmp / "natural_questions_front_train.json"), "--run-dir", str(tmp / "run"),
                        "--seed", "1", "--device", "cpu"])
            checkpoint = torch.load(tmp / "run" / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["tokenizer"]["version"], 2)
            self.assertIn("span_f1", json.loads((tmp / "run" / "history.jsonl").read_text().splitlines()[0]))
            self.assertTrue(any((tmp / "run" / "tensorboard").glob("events.out.tfevents.*")))


if __name__ == "__main__":
    unittest.main()
