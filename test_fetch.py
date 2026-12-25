"""Exercise restore and checksum failures using tiny local fixtures."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FetchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copy(Path(__file__).with_name("fetch-model"), self.root)
        (self.root / "results").mkdir()
        self.base = "llada-8b-q4km.gguf"
        self.standard = "LLaDA-8B-X2-HTP.v81"
        self.mixed = "LLaDA-8B-X2-HTP-Mixed.v81"
        for manifest, files in [("SHA256SUMS", [self.base]), ("X2-SHA256SUMS", [self.standard, self.mixed])]:
            (self.root / "results" / manifest).write_text("".join(
                f"{hashlib.sha256(name.encode()).hexdigest()}  models/{name}\n" for name in files))
        curl = self.root / "curl"
        curl.write_text("""#!/bin/bash
set -eu
while [[ $1 != -o ]]; do shift; done
echo "$3" >> calls
printf %s "${PAYLOAD:-${3##*/}}" > "$2"
""")
        curl.chmod(0o755)

    def fetch(self, *args, payload=""):
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", PAYLOAD=payload)
        return subprocess.run(["./fetch-model", *args], cwd=self.root, env=env, capture_output=True)

    def test_restore_and_reuse(self):
        for mode in ["cpu", "htp", "mixed", "htp"]:
            self.assertEqual(self.fetch(mode).returncode, 0)
        urls = (self.root / "calls").read_text().splitlines()
        self.assertEqual([url.split("/")[-1] for url in urls], [self.base, self.standard, self.mixed])
        for url in urls:
            self.assertRegex(url, r"/resolve/[0-9a-f]{40}/")

    def test_bad_download_and_existing_file(self):
        self.assertNotEqual(self.fetch(payload="bad").returncode, 0)
        dst = self.root / "models" / self.base
        self.assertFalse(dst.exists())
        dst.write_text("prior content")
        self.assertNotEqual(self.fetch().returncode, 0)
        self.assertEqual(dst.read_text(), "prior content")

    def test_invalid_layout(self):
        self.assertEqual(self.fetch("other").returncode, 2)
        self.assertFalse((self.root / "calls").exists())
