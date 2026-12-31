"""Fresh-directory and integrity tests for the offline reproduction exporter."""
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import paper_rebuild as release


class Export(unittest.TestCase):
    def test_file_counts(self):
        inputs=release.resources()
        sets=release.evidence.PINS
        self.assertEqual(len(inputs),len(sets)+sum(map(len,sets)))
        for tag in sets:
            paths=list(release.output_names(tag).values())
            self.assertEqual(len(paths),len(set(paths)))
            self.assertTrue(all(".." not in Path(q).parts and not Path(q).is_absolute()
                                for q in paths))

    def test_failures(self):
        # Reject a corrupted index, a corrupted panel and an unknown name.
        content=release.read(release.INDEX)
        old=release.read
        for bad in (release.INDEX,release.FILES/"figures_a.json"):
            with patch.object(release,"read",lambda f:old(f)+(b"x" if f==bad else b"")):
                with self.assertRaises(ValueError):
                    release.resources()
        changed=content.replace(b"verify_a.py",b"unknown.py")
        self.assertNotEqual(content,changed)
        with patch.object(release,"INDEX_SHA256",sha256(changed).hexdigest()):
            with patch.object(release,"read",lambda f:changed if f==release.INDEX else old(f)):
                with self.assertRaises(ValueError):
                    release.resources()

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp).resolve()
            dest=release.guard(d/"untouched")
            release.save(dest/"check",b"one")
            with self.assertRaises(FileExistsError):
                release.save(dest/"check",b"two")
            self.assertEqual((dest/"check").read_bytes(),b"one")
            with self.assertRaises(ValueError):
                release.guard(dest)
            with self.assertRaises(ValueError):
                release.guard(d/"missing"/"new")
            (d/".git").touch()
            with self.assertRaises(ValueError):
                release.guard(d/"new")
            with self.assertRaises(ValueError):
                release.guard(release.ROOT/"not_an_export")


if __name__=="__main__":
    unittest.main()
