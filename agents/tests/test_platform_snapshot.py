"""Offline tests for the allowlisted read-only platform snapshot builder."""

import json
from pathlib import Path
import tempfile
import unittest

from cfubench import platform_snapshot as snapshot


class PlatformSnapshotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.repo = self.base / "repo"
        self.cache = self.base / "cache"
        self.addCleanup(snapshot._chmod_tree, self.cache, writable=True)
        (self.repo / "src/main/scala/cpu").mkdir(parents=True)
        (self.repo / "src/main/scala/cpu/MiCoSoc.scala").write_text("// SoC\n")
        (self.repo / "src/main/scala/AgentCfu.scala").write_text("// scaffold\n")
        (self.repo / "sw/MiCo-Lib/targets").mkdir(parents=True)
        (self.repo / "sw/MiCo-Lib/targets/vexii_soc.mk").write_text("ALL=vexii_soc\n")
        (self.repo / "project").mkdir()
        (self.repo / "project/AgentCfuSourceFilter.scala").write_text("// filter\n")
        (self.repo / "build.sbt").write_text("// build\n")
        (self.repo / "secret.txt").write_text("never include\n")

    def build(self, **kwargs):
        options = {
            "files": ("build.sbt",),
            "dirs": ("src/main/scala", "sw/MiCo-Lib", "project"),
            "cache": self.cache,
        }
        options.update(kwargs)
        return snapshot.ensure_snapshot(self.repo, **options)

    def test_allowlist_inclusion_excludes_unlisted_and_git_target(self):
        (self.repo / "src/main/scala/.git").write_text("gitdir: secret\n")
        (self.repo / "src/main/scala/target").mkdir()
        (self.repo / "src/main/scala/target/generated.scala").write_text("generated\n")
        snap = self.build()
        paths = {item["path"] for item in snap.manifest["files"]}
        self.assertIn("build.sbt", paths)
        self.assertIn("src/main/scala/cpu/MiCoSoc.scala", paths)
        self.assertIn("sw/MiCo-Lib/targets/vexii_soc.mk", paths)
        self.assertNotIn("secret.txt", paths)
        self.assertNotIn("src/main/scala/.git", paths)
        self.assertNotIn("src/main/scala/target/generated.scala", paths)
        self.assertFalse((snap.root / "secret.txt").exists())
        self.assertFalse((snap.root / "src/main/scala/.git").exists())
        self.assertEqual(snap.manifest["schema"], "platform/1")
        self.assertEqual(snap.manifest["manifest_digest"], snap.digest)
        self.assertEqual(snap.root.name, "repo")
        self.assertTrue(snap.manifest_path.is_file())
        self.assertEqual(snap.manifest_path.name, "platform.manifest.json")

    def test_reuses_content_addressed_snapshot_and_detects_manifest_tamper(self):
        first = self.build()
        second = self.build()
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.root, second.root)
        self.assertEqual(len(list(self.cache.iterdir())), 1)
        snapshot._chmod_tree(first.root.parent, writable=True)
        first.manifest_path.write_text(
            json.dumps({**first.manifest, "allowlist": {"files": ["tampered"], "dirs": []}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.build()

    def test_detects_cached_file_tamper_without_trusting_manifest(self):
        first = self.build()
        snapshot._chmod_tree(first.root.parent, writable=True)
        (first.root / "build.sbt").write_text("// tampered\n")
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            self.build()

    def test_rejects_symlinks_inside_allowlisted_tree(self):
        outside = self.base / "outside.scala"
        outside.write_text("// outside\n")
        (self.repo / "src/main/scala/link.scala").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.build()

    def test_rejects_symlink_in_an_ancestor_directory(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "MiCoSoc.scala").write_text("// outside\n")
        (self.repo / "linked").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.build(files=(), dirs=("linked",))

    def test_rejects_missing_required_path(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self.build(files=("build.sbt", "sw/not-there"))

    def test_manifest_path_list_is_sorted_and_hashes_match_files(self):
        snap = self.build()
        paths = [item["path"] for item in snap.manifest["files"]]
        self.assertEqual(paths, sorted(paths))
        for item in snap.manifest["files"]:
            self.assertEqual(item["sha256"], snapshot._sha256(snap.root / item["path"])[0])

    def test_irrelevant_submodule_gitlinks_are_ignored(self):
        links = {"ext/PolyBenchC": "a" * 40, "sw": "b" * 40, "sw/MiCo-Lib": "c" * 40}
        self.assertEqual(
            snapshot._relevant_gitlinks(links, ("build.sbt",), ("sw/MiCo-Lib",)),
            {"sw": "b" * 40, "sw/MiCo-Lib": "c" * 40},
        )
