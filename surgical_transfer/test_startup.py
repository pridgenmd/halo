"""Exercise scratch provisioning safeguards with local fixtures only."""

import json
import os
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from startup import builder, provision


class TestStartup(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.enterContext(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=True))

    def test_lock_covers_all_supplements(self):
        rows = builder.LOCK
        self.assertEqual(Counter(r["kind"] for r in rows), {"wheel": 18, "sdist": 2, "build": 3})
        self.assertEqual(len({r["name"] for r in rows}), 23)
        self.assertEqual(len(provision.pins()), 24)
        self.assertEqual({r["name"] for r in rows if r["kind"] == "sdist"}, {"gym", "pybullet"})
        for r in rows:
            self.assertRegex(r["sha256"], "^[0-9a-f]{64}$")
            self.assertTrue(r["url"].startswith("https://files.pythonhosted.org/packages/"))

    def test_offline_never_fetches(self):
        with patch.object(builder, "urlopen") as download:
            with self.assertRaisesRegex(RuntimeError, "offline mode"):
                builder.fetch(builder.LOCK[0], self.root)
            download.assert_not_called()

    def test_bad_source_digest(self):
        r = next(x for x in builder.LOCK if x["name"] == "pybullet")
        mirror = self.root / "archives"
        mirror.mkdir()
        (mirror / r["url"].split("/")[-1]).write_bytes(b"unexpected")
        os.environ["HALO_SIM_ARCHIVES"] = str(mirror)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            builder.fetch(r, self.root)

    def test_refuse_to_shadow_existing(self):
        with (
            patch.object(provision.metadata, "version", return_value="0.1"),
            self.assertRaisesRegex(RuntimeError, "Refusing to replace"),
        ):
            provision.signature({"gym": "0.26.2"})

    def test_detect_stale_cache(self):
        tree = self.root / "simulation"
        tree.mkdir()
        file = tree / "example"
        file.write_bytes(b"fixture")
        info = {"missing": {}}
        receipt = {"environment": info, "files": provision.inventory(tree)}
        (self.root / "receipt.json").write_text(json.dumps(receipt))
        self.assertEqual(provision.validate(self.root, info), tree)
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Cached simulator changed"):
            provision.validate(self.root, info)

    def test_no_symlinks(self):
        (self.root / "link").symlink_to(self.root)
        with self.assertRaises(ValueError):
            provision.inventory(self.root)
