"""Offline checks for the GLM pair window's accuracy measurements."""
import math
import unittest

from glm5_next_lossy import compare, greedy


class Accuracy(unittest.TestCase):
    def setUp(self):
        self.ref = dict(prompt=[1, 2], generated=[7] * 64,
                        top=[{"a": math.log(.6), "b": math.log(.2)}] * 64)

    def test_change_at_zero_and_unshared_tail(self):
        actual = dict(self.ref, generated=[9] + [7] * 63,
                      top=[{"a": math.log(.3), "c": math.log(.6)}] + self.ref["top"][1:])
        m = compare(self.ref, actual)
        self.assertEqual((m["first"], m["expected"], m["actual"], m["top1"]), (0, 7, 9, 63))
        kl = .6 * math.log(2) + .4 * math.log(.4 / .7)
        self.assertAlmostEqual(m["kl"], kl / 64)
        self.assertAlmostEqual(m["common_history_kl"], kl)

    def test_equal_ids_without_top_logprobs(self):
        m = compare(self.ref, dict(self.ref, top=None))
        self.assertIsNone(m["first"])
        self.assertIsNone(m["kl"])
        self.assertEqual(m["top1"], 64)

    def test_bad_inputs(self):
        for change in (dict(prompt=[3]), dict(generated=[7] * 63), dict(top=[{}])):
            with self.assertRaises(ValueError):
                compare(self.ref, dict(self.ref, **change))

    def test_bpe_and_cold_length(self):
        result = dict(prompt=[1, 2], usage=dict(prompt_tokens=2, completion_tokens=64),
                      choices=[dict(text=" x\n" * 32, finish_reason="length",
                                    logprobs=dict(tokens=[" x", "\n"] * 32))])
        vocab = {"Ġx": 7, "Ċ": 3}
        self.assertEqual(greedy(result, 2, vocab)["generated"], [7, 3] * 32)
        result["usage"]["prompt_tokens_details"] = {"cached_tokens": 1}
        with self.assertRaises(ValueError):
            greedy(result, 2, vocab)


if __name__ == "__main__":
    unittest.main()
