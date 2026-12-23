import random
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from model import PAD, Seq2Seq
from train import batches, run_epoch, split, tokenizer, translate

EN = ["I eat rice", "I drink water", "he eats rice", "she drinks water", "this is a book", "that is a house",
      "my name is Ram", "the water is cold", "the house is big", "the book is good"]
NE = ["म भात खान्छु", "म पानी पिउँछु", "ऊ भात खान्छ", "उनी पानी पिउँछिन्", "यो किताब हो", "त्यो घर हो",
      "मेरो नाम राम हो", "पानी चिसो छ", "घर ठूलो छ", "किताब राम्रो छ"]


class TestNMT(unittest.TestCase):
    def test_split_has_no_shared_sources(self):
        pairs = [(f"s{i // 2}", f"t{i}") for i in range(100)]
        parts = [{s for s, _ in x} for x in split(pairs, 10)]
        self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])

    def test_padding_does_not_change_output(self):
        torch.manual_seed(0)
        m = Seq2Seq(20, 20, 16, 32).eval()
        a, tgt = torch.tensor([[5, 6, 3]]), torch.tensor([[2, 7]])
        b = torch.tensor([[5, 6, 3, PAD, PAD]])
        self.assertTrue(torch.allclose(m(a, tgt), m(b, tgt), atol=1e-5))

    def test_can_memorise_ten_sentences(self):
        random.seed(0)
        torch.manual_seed(0)
        pairs = list(zip(EN, NE))
        with tempfile.TemporaryDirectory() as d:
            s, t = tokenizer(EN, Path(d) / "en", 60), tokenizer(NE, Path(d) / "ne", 80)
            m = Seq2Seq(len(s), len(t), 32, 64, dropout=0.0)
            opt, loss = torch.optim.Adam(m.parameters(), 5e-3), nn.CrossEntropyLoss(ignore_index=PAD)
            for _ in range(150):
                run_epoch(m, batches(pairs, s, t, 10, "cpu"), loss, opt)
            self.assertEqual(translate(m, EN, s, t, "cpu"), NE)


if __name__ == "__main__":
    unittest.main()
