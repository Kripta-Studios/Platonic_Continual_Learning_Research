from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pcl.provenance import identify


class ProvenanceTests(unittest.TestCase):
    def test_explicit_folder_uses_content_hashes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "model.safetensors").write_bytes(b"test")
            self.assertEqual(identify(path)["local_files_sha256"]["model.safetensors"],
                             sha256(b"test").hexdigest())
        sha = "a" * 40
        self.assertEqual(identify(Path("models") / "snapshots" / sha / "text_jepa"),
                         {"revision": sha})

