"""Unit tests for clause chunking in pipeline."""

from __future__ import annotations

import unittest

from pocket_vox.pipeline import extract_ready_chunks


class TestPipelineChunking(unittest.TestCase):
    def test_sentence_mode_keeps_complements_and_lists_together(self):
        for text in (
            "Gravity is the force that attracts any two objects with mass.",
            "The boiling point of water at standard atmospheric pressure is 100 degrees Celsius.",
            "A rainbow is an optical phenomenon caused by the reflection, refraction, and dispersion of sunlight by water droplets in the atmosphere.",
        ):
            buffer = ""
            for word in text.split():
                ready, buffer, _ = extract_ready_chunks(
                    buffer + word + " ", False, prefer_sentences=True
                )
                self.assertEqual(ready, [text] if word.endswith(".") else [])

    def test_sentence_mode_bounds_unpunctuated_speech(self):
        ready, tail, _ = extract_ready_chunks("word " * 24 + "partial", False, prefer_sentences=True)
        self.assertEqual(len(ready[0].split()), 24)
        self.assertEqual(tail, "partial")

    def test_skips_tiny_opening_clause(self):
        text = "Yes, the first useful phrase has enough words, then more"
        ready, tail, emitted = extract_ready_chunks(text, False)
        self.assertEqual(ready, ["Yes, the first useful phrase has enough words,"])
        self.assertEqual(tail, "then more")
        self.assertTrue(emitted)
        self.assertEqual(extract_ready_chunks("Yes, " + "word " * 8, False)[0], [])

    def test_long_text_keeps_partial_word_and_prefers_conjunction(self):
        text = "word " * 8 + "but word part"
        ready, tail, _ = extract_ready_chunks(text, False)
        self.assertEqual(ready, [("word " * 8).strip()])
        self.assertEqual(tail, "but word part")
        ready, tail, _ = extract_ready_chunks("word " * 40 + "part", True)
        self.assertEqual(len(ready[0].split()), 40)
        self.assertEqual(tail, "part")

    def test_sentence_boundary_splits_multiple(self) -> None:
        ready, rem, emitted = extract_ready_chunks(
            "Hello world. How are you? Still typing",
            emitted_first_chunk=False,
        )
        self.assertEqual(ready, ["Hello world. How are you?"])
        self.assertEqual(rem, "Still typing")
        self.assertTrue(emitted)

    def test_streamed_opener_and_configurable_limits(self):
        self.assertEqual(extract_ready_chunks("Great. ", False), ([], "Great. ", False))
        text = "Great. " + "word " * 9 + "part"
        ready, tail, _ = extract_ready_chunks(text, False)
        self.assertEqual(len(ready[0].split()), 10)
        self.assertEqual(tail, "part")
        self.assertEqual(extract_ready_chunks(text, False, 7, 1, 16)[0], ["Great."])
        self.assertEqual(extract_ready_chunks("Yes. Okay. ", True)[0], ["Yes.", "Okay."])

    def test_early_clause_split_only_before_first_chunk(self) -> None:
        long_clause = (
            "When you study distributed systems carefully and read the paper, "
            "you notice several tradeoffs"
        )
        ready, rem, emitted = extract_ready_chunks(
            long_clause,
            emitted_first_chunk=False,
            min_words=10,
        )
        self.assertEqual(
            ready, ["When you study distributed systems carefully and read the paper,"]
        )
        self.assertEqual(rem, "you notice several tradeoffs")
        self.assertTrue(emitted)

        ready2, rem2, emitted2 = extract_ready_chunks(
            "another long clause with a comma, and more words after it",
            emitted_first_chunk=True,
            min_words=5,
        )
        self.assertEqual(ready2, [])
        self.assertEqual(
            rem2, "another long clause with a comma, and more words after it"
        )
        self.assertTrue(emitted2)


if __name__ == "__main__":
    unittest.main()
