"""Per-token BIO labels for the front model (#16), derived from a question and its DB-tagged sentence.

The JSON data keeps the tagged sentence as the target. Labels are built at training time because
retraining the tokenizer moves token boundaries:

    KEEP      (O) a question token outside every tag span
    <tag>     (B) the first token of a span; the tag text, value tags without their #n by default
    CONTINUE  (I) a later token of the same span, spaces inside the span included

    python -m src.front.bio --data data/v2/generated/natural_questions.json
reports how much of a dataset survives sentence -> labels -> sentence.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

from .tokenizer import FrontTokenizer, TAG_RE

KEEP, CONTINUE = "KEEP", "CONTINUE"
VALUE_NUMBER = re.compile(r"^\[(?P<key>[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*|AGG_VALUE), "
                          r"(?P<type>string|numeric|date)(?:, #(?P<number>[1-3]))?\]$")
SCHEMA_TAG = re.compile(r"[<{](?P<table>[A-Za-z_][A-Za-z_0-9]*)(?:\.(?P<column>[A-Za-z_][A-Za-z_0-9]*), \w+)?[>}]")
ARTICLE = re.compile(r"\b([Aa])n? $")
AN_AT_END = re.compile(r"\b([Aa])n $")
ARTICLE_BEFORE_TAG = re.compile(r"\b([Aa])n? (?=[<{\[])")
VOCABULARY_PATH = Path(__file__).resolve().parents[1] / "data_generation" / "natural_questions" / "mappings.json"
MAX_EXAMPLES = 3


class AlignmentError(ValueError):
    """The sentence cannot be expressed as labels on the question; kind names the reason."""

    def __init__(self, kind, message):
        super().__init__(f"{kind}: {message}")
        self.kind = kind


def load_vocabulary(path=VOCABULARY_PATH):
    """The surface words natural_questions/generate.py substitutes for each table, column and {*}."""
    words = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"tables": {key: entry["singular"] + entry["plural"] for key, entry in words["tables"].items()},
            "columns": {key: entry["singular"] + entry["plural"] for key, entry in words["columns"].items()},
            "star": list(words["star"])}


def _surfaces(tag, vocabulary):
    if vocabulary is None:
        return None
    if tag == "{*}":
        return vocabulary["star"]
    field = SCHEMA_TAG.fullmatch(tag)
    if field is None:
        return None
    group = "columns" if field["column"] else "tables"
    return vocabulary[group].get(field["table"] + (f".{field['column']}" if field["column"] else ""))


def _literal(text, before_tag):
    """Escape a literal; an article right before a tag may be a or an, as the generator fixes it."""
    article = ARTICLE.search(text) if before_tag else None
    if article is None:
        return re.escape(text)
    return re.escape(text[:article.start()]) + article[1] + "n? "


def _pattern(sentence, vocabulary=None, values=None, shortest=False):
    """A regex over the question with one group per tag of the sentence.

    A value tag matches exactly its values text, a table/column/{*} tag one of its known surface words
    (longest first, or shortest first to probe for ambiguity), and anything else the fewest characters
    (the most, when shortest is set).
    """
    tags = list(TAG_RE.finditer(sentence))
    bounds = [0] + [edge for tag in tags for edge in tag.span()] + [len(sentence)]
    literals = [sentence[start:end] for start, end in zip(bounds[::2], bounds[1::2])]
    body = []
    for index, literal in enumerate(literals):
        body.append(_literal(literal, index < len(tags)))
        if index == len(tags):
            break
        tag = tags[index][0]
        value = (values or {}).get(tag)
        surfaces = _surfaces(tag, vocabulary)
        if value is not None:
            body.append(f"({re.escape(str(value['text']))})")
        elif surfaces:
            ordered = sorted(surfaces, key=len, reverse=not shortest)
            body.append("((?i:" + "|".join(re.escape(word) for word in ordered) + "))")
        else:
            body.append("(.+)" if shortest else "(.+?)")
    return re.compile("".join(body), re.DOTALL), [tag[0] for tag in tags]


def align(question, sentence, vocabulary=None, values=None):
    """Return (spans, ambiguous): the (start, end, tag) character spans of the question each tag replaces.

    vocabulary (load_vocabulary) and values (the row's values field) pin the span boundaries; without them
    the shortest spans are taken. ambiguous is True when other span boundaries would also fit.
    """
    pattern, tags = _pattern(sentence, vocabulary, values)
    match = pattern.fullmatch(question)
    if match is None:
        loose = _pattern(sentence)[0]
        if _pattern(sentence.strip(), vocabulary, values)[0].fullmatch(question.strip()):
            raise AlignmentError("outer whitespace", "the question and the sentence differ only in leading "
                                                     "or trailing whitespace")
        empty = re.compile(loose.pattern.replace("(.+?)", "(.*?)"), re.DOTALL).fullmatch(question)
        if empty and "" in empty.groups():
            raise AlignmentError("tag without words", "a tag stands for no text in the question")
        if loose.fullmatch(question):
            raise AlignmentError("unknown surface", "a tag's words are not its values text or vocabulary entry")
        raise AlignmentError("text differs", "the question is not the sentence with its tags replaced by words")
    spans = [(match.start(index), match.end(index), tag) for index, tag in enumerate(tags, 1)]
    other = _pattern(sentence, vocabulary, values, shortest=True)[0].fullmatch(question)
    return spans, [other.span(i) for i in range(1, len(tags) + 1)] != [span[:2] for span in spans]


def same_but_articles(restored, sentence):
    """True when the two sentences differ only in a/an right before a tag."""
    return ARTICLE_BEFORE_TAG.sub(r"\1 ", restored) == ARTICLE_BEFORE_TAG.sub(r"\1 ", sentence)


def label_name(tag, numbered=False):
    """The B label of a tag: value tags lose their #n unless numbered is set."""
    value = VALUE_NUMBER.match(tag)
    if numbered or value is None:
        return tag
    return f"[{value['key']}, {value['type']}]"


def renumber(labels):
    """Give unnumbered value labels #1, #2, ... per key in order of appearance, the rule verify.py checks."""
    counts = Counter()
    result = []
    for label in labels:
        value = VALUE_NUMBER.match(label)
        if value is not None and value["number"] is None:
            counts[value["key"]] += 1
            label = f"[{value['key']}, {value['type']}, #{counts[value['key']]}]"
        result.append(label)
    return result


def to_labels(tokenizer, question, sentence, numbered=False, vocabulary=None, values=None, spans=None):
    """Return (token_ids, labels) with one label per encode_question token.

    vocabulary and values pin the span boundaries as in align; spans skips the alignment when already known.
    """
    if spans is None:
        spans, _ = align(question, sentence, vocabulary, values)
    pieces = tokenizer.question_pieces(question)
    starts = {start for _, start, _ in pieces}
    ends = {end for _, _, end in pieces}
    for start, end, tag in spans:
        if start not in starts or end not in ends:
            raise AlignmentError("token boundary", f"{question[start:end]!r} for {tag} does not start and end "
                                                   "on token boundaries")
    labels = []
    span_index = 0
    labeled = None  # index of the span whose B label is already written
    for _, start, _ in pieces:
        while span_index < len(spans) and spans[span_index][1] <= start:
            span_index += 1
        if span_index < len(spans) and spans[span_index][0] <= start:
            labels.append(CONTINUE if labeled == span_index else label_name(spans[span_index][2], numbered))
            labeled = span_index
        else:
            labels.append(KEEP)
    return [token for token, _, _ in pieces], labels


def from_labels(tokenizer, question, labels):
    """Rebuild the tagged sentence; unnumbered value labels are numbered per key in order of appearance."""
    pieces = tokenizer.question_pieces(question)
    if len(labels) != len(pieces):
        raise ValueError(f"expected {len(pieces)} labels, got {len(labels)}")
    tags = iter(renumber([label for label in labels if label not in (KEEP, CONTINUE)]))
    parts = []
    written = 0  # bytes of one multi-byte character are separate tokens over the same characters
    previous = None
    for (_, start, end), label in zip(pieces, labels):
        if label == CONTINUE:
            if previous in (None, KEEP):
                raise ValueError(f"CONTINUE at character {start} does not follow a tag label")
        elif label == KEEP:
            if end > written:
                parts.append(question[max(start, written):end])
        else:
            # The generator turns "a <tag>" into "an order date"; tagged sentences always say "a" before a tag.
            text = "".join(parts)
            article = AN_AT_END.search(text)
            parts = [text[:article.start(1) + 1] + " "] if article else [text]
            parts.append(next(tags))
        written = max(written, end)
        previous = label
    return "".join(parts)


def load_tokenizer(checkpoint, rows, vocab_size):
    if checkpoint is not None:
        import torch

        return FrontTokenizer.from_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["tokenizer"])
    return FrontTokenizer.fit((text for row in rows for text in (row["input"], row["output"])), vocab_size=vocab_size)


def report(rows, tokenizer, vocabulary=None):
    """Round-trip every row and count where it fails, by kind."""
    counts = Counter()
    examples = {}
    label_set = {True: set(), False: set()}
    lengths = Counter()

    def note(kind, row, detail=""):
        counts[kind] += 1
        examples.setdefault(kind, [])
        if len(examples[kind]) < MAX_EXAMPLES:
            examples[kind].append({"id": row["id"], "input": row["input"], "output": row["output"],
                                   **({"detail": detail} if detail else {})})

    for row in rows:
        question, sentence = row["input"], row["output"]
        try:
            spans, ambiguous = align(question, sentence, vocabulary, row.get("values"))
        except AlignmentError as error:
            note(error.kind, row)
            continue
        if ambiguous:
            note("ambiguous span boundaries (information)", row)
        for start, end, tag in spans:
            value = row.get("values", {}).get(tag)
            if value is not None and question[start:end] != str(value["text"]):
                note("value span differs from the values field", row, f"{question[start:end]!r} vs {value['text']!r}")
                break
        try:
            ids, numbered = to_labels(tokenizer, question, sentence, numbered=True, spans=spans)
            _, unnumbered = to_labels(tokenizer, question, sentence, spans=spans)
        except AlignmentError as error:
            note(error.kind, row, str(error))
            continue
        label_set[True].update(numbered)
        label_set[False].update(unnumbered)
        lengths["question tokens"] += len(ids)
        lengths["tagged sentence tokens"] += len(tokenizer.encode_output(sentence))
        counts["labeled"] += 1
        restored = from_labels(tokenizer, question, numbered)
        if restored != sentence:
            if same_but_articles(restored, sentence):
                note("round trip differs only in a/an before a tag", row, restored)
            else:
                note("round trip with numbered labels differs", row, restored)
        elif (restored := from_labels(tokenizer, question, unnumbered)) != sentence:
            note("renumbering changes the value numbers", row, restored)
        else:
            counts["round trip exact"] += 1
    return {
        "rows": len(rows),
        "counts": dict(counts.most_common()),
        "labels": {"numbered": len(label_set[True]), "without value numbers": len(label_set[False])},
        "mean tokens per row": {name: round(total / max(counts["labeled"], 1), 1)
                                for name, total in lengths.items()},
        "examples": examples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="natural_questions JSON (input, output, values)")
    parser.add_argument("--checkpoint", type=Path, help="front checkpoint whose tokenizer to use; "
                                                         "otherwise a tokenizer is fitted on --data")
    parser.add_argument("--vocab-size", type=int, default=2048, help="vocabulary size when fitting")
    parser.add_argument("--mappings", type=Path, default=VOCABULARY_PATH,
                        help="natural_questions vocabulary that pins table/column span boundaries")
    parser.add_argument("--output", type=Path, help="also write the report as JSON")
    args = parser.parse_args(argv)
    rows = json.loads(args.data.read_text(encoding="utf-8-sig"))
    result = report(rows, load_tokenizer(args.checkpoint, rows, args.vocab_size), load_vocabulary(args.mappings))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
