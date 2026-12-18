import struct
import unittest

import glm5_mtp_probe as probe


class ProbeTest(unittest.TestCase):
    def test_alignment_and_conditionals(self):
        rows = [(i, i + 1, i + 2, i + 3) for i in range(8)]
        self.assertEqual(probe.acceptance(rows), [(7, 7), (6, 6), (5, 5)])
        rows[0] = (0, 0, 2, 3)
        rows[1] = (1, 2, 0, 4)
        self.assertEqual(probe.acceptance(rows), [(6, 7), (4, 5), (3, 3)])

    def test_overlap_keeps_layers_separate(self):
        picks = [(0, 1, 0, 1), (0, 1, 2, 3), (0, 2, 4, 5), (2, 3, 6, 7)]
        self.assertEqual(probe.distinct(picks, 4, 2), (6, 8))
        self.assertEqual(probe.distinct(picks, 2, 2), (20 / 6, 4))

    def test_byte_pieces(self):
        pieces = ["\n", " ä", "<s>", "�", "�"]
        choice = {"text": "\n ä<s>ä", "logprobs": {"tokens": pieces, "text_offset": [0, 1, 4, 7, 8]}}
        vocab = {"Ċ": 1, "ĠÃ¤": 2, "Ã": 4, "¤": 5}
        self.assertEqual(probe.generated_ids(choice, vocab, {"<s>": 3}), [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            probe.generated_ids(dict(choice, text="\n ä<s>�"), vocab, {"<s>": 3})

    def test_frame_order_and_validation(self):
        missing = 0xffffffff
        data = bytearray(struct.pack("<12I", 2, 0, 42, 8, 10, 11, missing, missing, 11, missing, missing, missing))
        for layer in range(42):
            data.extend(struct.pack("<16I", *range(layer, layer + 16)))
        rows, picks = probe.read_frame(data, 2)
        self.assertEqual(probe.acceptance(rows), [(1, 1), (0, 0), (0, 0)])
        self.assertEqual(picks[0][8:16], list(range(1, 9)))
        self.assertEqual(picks[1][-8:], list(range(49, 57)))
        for bad in (data[:-1], data * 2):
            with self.assertRaises(ValueError):
                probe.read_frame(bad, 2)
        for word, value in ((1, 2), (6, 12), (12, 1), (13, 288)):
            bad = data.copy()
            struct.pack_into("<I", bad, word * 4, value)
            with self.assertRaises(ValueError):
                probe.read_frame(bad, 2)


if __name__ == "__main__":
    unittest.main()
