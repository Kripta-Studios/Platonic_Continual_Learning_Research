import unittest
from types import SimpleNamespace

import torch
from transformers import BatchEncoding

from pcl.binding_data import examples
from pcl.kv_fallback import rotation
from pcl.models import Encoder
from pcl.reader import Reader


class PhaseTwoModelTests(unittest.TestCase):
    def test_padding_and_token_limit_without_checkpoint(self):
        enc = Encoder.__new__(Encoder)
        enc.name, enc.device, enc.max_length = "minilm", "cpu", 512

        def tokenize(texts, **kwargs):
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.arange(1, n + 1) for n in texts], batch_first=True
            )
            return BatchEncoding({"input_ids": ids, "attention_mask": (ids > 0).long()})

        enc.tokenizer = tokenize
        enc.model = lambda input_ids, attention_mask: SimpleNamespace(
            last_hidden_state=torch.stack(
                (input_ids.float(), torch.ones_like(input_ids).float()), dim=-1
            )
        )
        pair = enc.encode([2, 512])
        torch.testing.assert_close(pair[0], enc.encode([2])[0])
        states = enc.token_states([2, 512], torch.eye(2))
        self.assertEqual([len(x) for x in states], [2, 512])
        self.assertEqual(states[0].dtype, torch.bfloat16)
        with self.assertRaises(ValueError):
            enc.encode([513])

    def test_soft_insertion_width_and_supervision(self):
        reader = Reader.__new__(Reader)
        reader.device, reader.dtype, reader.pad = torch.device("cpu"), torch.float32, 0
        reader.embeddings = torch.nn.Embedding(10, 4)
        reader.embeddings.requires_grad_(False)
        reader.embeddings.register_forward_hook(
            lambda module, inputs, out: out.requires_grad_(True)
        )
        reader.parts = lambda row, e, t: ([1, 2], [3], [4, 5])
        prefix = torch.randn(1, 16, 4, requires_grad=True)
        x, mask, labels = reader.batch([{}], "latent", prefix, training=True)
        torch.testing.assert_close(x[:, 2:18], prefix)
        self.assertEqual(mask.sum(), 21)
        self.assertTrue((labels[:, :19] == -100).all())
        x.sum().backward()
        self.assertTrue((prefix.grad == 1).all())

    def test_rotary_roundtrip(self):
        x = torch.randn(3, 2, 16, 8)
        theta = torch.randn(3, 16, 4).repeat(1, 1, 2)
        y = rotation(x, theta.cos(), theta.sin())
        torch.testing.assert_close(rotation(y, theta.cos(), theta.sin(), True), x)

    def test_swap_changes_truth_only(self):
        rows = examples("test", 8, 7)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["question"], b["question"])
            self.assertNotEqual(a["answer"], b["answer"])
            self.assertEqual(
                sorted(a["statement"].lower().replace(".", "").split()),
                sorted(b["statement"].lower().replace(".", "").split()),
            )
