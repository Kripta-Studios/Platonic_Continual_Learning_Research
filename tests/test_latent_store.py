from pathlib import Path
import tempfile
import unittest

import torch

from pcl.latent_store import LatentStore


class LatentStoreTests(unittest.TestCase):
    def test_reload_order_precision_and_atomic_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite"
            vectors = torch.randn(2, 8)
            with LatentStore(path) as store:
                store.write("v1", ["a", "b"], vectors)
                store.write("v1", ["a", "b"], vectors)
                with self.assertRaises(ValueError):
                    store.write("v1", ["c", "a"], vectors)
            with LatentStore(path) as store:
                torch.testing.assert_close(store.read("v1", ["b", "a"]), vectors.flip(0).bfloat16())
                with self.assertRaises(KeyError):
                    store.read("v1", ["c"])

