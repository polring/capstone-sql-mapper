"""src/front/bio.py: tagged sentence <-> per-token BIO labels (#16)."""

import unittest

from src.front import bio
from src.front.bio import CONTINUE, KEEP, AlignmentError
from src.front.tokenizer import FrontTokenizer, schema_names

VOCABULARY = bio.load_vocabulary()


def words(tokenizer, question, labels):
    """Labels per whitespace-separated word: the first label of each word's tokens."""
    pieces = tokenizer.question_pieces(question)
    result = []
    for (_, start, _), label in zip(pieces, labels):
        if question[start] != " " and (start == 0 or question[start - 1] == " "):
            result.append(label)
    return result


class BioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        texts = ["show me the membership level of each buyer.", "the largest quantity in stock in products?",
                 "collect the orders rows that share an order date value."] * 3
        cls.tokenizer = FrontTokenizer.fit(texts, vocab_size=2048)

    def round_trip(self, question, sentence, values=None):
        _, labels = bio.to_labels(self.tokenizer, question, sentence, vocabulary=VOCABULARY, values=values)
        self.assertEqual(bio.from_labels(self.tokenizer, question, labels), sentence)
        return labels

    def test_question_pieces_match_encode_question(self):
        for question in ("show me the membership level of each buyer.", "café owners named Zoë?"):
            pieces = self.tokenizer.question_pieces(question)
            self.assertEqual([token for token, _, _ in pieces], self.tokenizer.encode_question(question))
            spans = list(dict.fromkeys((start, end) for _, start, end in pieces))  # bytes of é share one span
            self.assertEqual([start for start, _ in spans], [0] + [end for _, end in spans[:-1]])
            self.assertEqual(spans[-1][1] if spans else 0, len(question))

    def test_issue_example(self):
        question = "show me the membership level of each buyer."
        labels = self.round_trip(question, "show me the {customers.membership, string} of each <customers>.")
        self.assertEqual(words(self.tokenizer, question, labels),
                         [KEEP, KEEP, KEEP, "{customers.membership, string}", CONTINUE, KEEP, KEEP, "<customers>"])
        space_after_membership = question.index(" level")
        index = next(i for i, (_, s, _) in enumerate(self.tokenizer.question_pieces(question))
                     if s == space_after_membership)
        self.assertEqual(labels[index], CONTINUE)  # spaces inside a span continue it
        self.assertEqual(labels[-1], KEEP)  # the full stop

    def test_vocabulary_pins_span_boundaries(self):
        question, sentence = "the largest quantity in stock in products?", "the largest {items.stock, numeric} in <items>?"
        spans, ambiguous = bio.align(question, sentence, VOCABULARY)
        self.assertEqual([question[s:e] for s, e, _ in spans], ["quantity in stock", "products"])
        self.assertFalse(ambiguous)
        loose, ambiguous = bio.align(question, sentence)  # without vocabulary the shortest span wins
        self.assertEqual(question[loose[0][0]:loose[0][1]], "quantity")
        self.assertTrue(ambiguous)

    def test_values_pin_value_spans(self):
        question = "rows where order date matches any of (Nov 11, 2026, 2026-02-14)?"
        sentence = ("rows where <orders.order_date, date> matches any of "
                    "([orders.order_date, date, #1], [orders.order_date, date, #2])?")
        values = {"[orders.order_date, date, #1]": {"text": "Nov 11, 2026", "db_value": "2026-11-11"},
                  "[orders.order_date, date, #2]": {"text": "2026-02-14", "db_value": "2026-02-14"}}
        spans, _ = bio.align(question, sentence, VOCABULARY, values)
        self.assertEqual([question[s:e] for s, e, _ in spans][1:], ["Nov 11, 2026", "2026-02-14"])
        labels = self.round_trip(question, sentence, values)
        self.assertEqual(labels.count("[orders.order_date, date]"), 2)  # numbers are restored by order

    def test_article_fixed_by_the_generator(self):
        self.round_trip("collect the orders rows that share an order date value.",
                        "collect the <orders> rows that share a <orders.order_date, date> value.")

    def test_numbered_labels_keep_value_numbers(self):
        question, sentence = "price above 5.", "<items.price, numeric> above [items.price, numeric, #1]."
        _, labels = bio.to_labels(self.tokenizer, question, sentence, numbered=True, vocabulary=VOCABULARY)
        self.assertIn("[items.price, numeric, #1]", labels)

    def test_renumber_per_key(self):
        labels = ["[items.price, numeric]", "[AGG_VALUE, numeric]", "[items.price, numeric]", "<items>",
                  "[items.price, numeric, #3]"]
        self.assertEqual(bio.renumber(labels), ["[items.price, numeric, #1]", "[AGG_VALUE, numeric, #1]",
                                                "[items.price, numeric, #2]", "<items>",
                                                "[items.price, numeric, #3]"])

    def test_alignment_errors(self):
        cases = {
            "text differs": ("show all items", "list {*} of <items>"),
            "tag without words": ("show  of items", "show {*} of <items>"),
            "outer whitespace": ("show items ", "show <items>"),
            "unknown surface": ("show gadgets", "show <items>"),
        }
        for kind, (question, sentence) in cases.items():
            with self.subTest(kind), self.assertRaises(AlignmentError) as caught:
                bio.align(question, sentence, VOCABULARY)
            self.assertEqual(caught.exception.kind, kind)

    def test_span_inside_a_token(self):
        tokenizer = FrontTokenizer.fit(["itemsx itemsx itemsx"], vocab_size=2048, names=schema_names())
        with self.assertRaises(AlignmentError) as caught:
            bio.to_labels(tokenizer, "itemsx", "<items>x")
        self.assertEqual(caught.exception.kind, "token boundary")

    def test_from_labels_rejects_bad_sequences(self):
        question = "show items"
        count = len(self.tokenizer.question_pieces(question))
        with self.assertRaisesRegex(ValueError, "CONTINUE"):
            bio.from_labels(self.tokenizer, question, [CONTINUE] + [KEEP] * (count - 1))
        with self.assertRaisesRegex(ValueError, "expected"):
            bio.from_labels(self.tokenizer, question, [KEEP])


if __name__ == "__main__":
    unittest.main()
