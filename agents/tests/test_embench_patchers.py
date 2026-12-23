"""Offline contracts for trusted Embench patches and the split Huffbench oracle.

Only lightweight native compilation is used: no make, simulator, synthesis, model,
network, or persistent run workspace is involved.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import yaml

from agents.cfu_design_agent.benchmark import embench, embench_integrity as integrity, tflm
from agents.cfu_design_agent.benchmark import embench_patchers as patchers
from agents.cfu_design_agent.runtime.policy import load_policy
from agents.cfu_design_agent.runtime.tools import RepoToolbox
from agents.tests.common import REPO_ROOT


def _sources(name: str) -> dict[str, str]:
    return {Path(rel).name: (REPO_ROOT / rel).read_text()
            for rel in embench.benchmark_source_files(REPO_ROOT, name)}


def _replace_body(source: str, name: str, body: str) -> str:
    parsed = integrity._parse(source)
    function = next(obj for obj in parsed.objects
                    if obj.name == name and obj.body is not None)
    brace = next(token for token in parsed.tokens
                 if function.start <= token.start < function.end and token.value == "{")
    return source[:brace.start] + "{\n" + body + "\n}" + source[function.end:]


class PatchPipelineTest(unittest.TestCase):
    def test_deterministic_results_and_caller_sources_not_mutated(self) -> None:
        for name in ("crc32", "statemate", "huffbench"):
            with self.subTest(name=name):
                sources = _sources(name)
                original = copy.deepcopy(sources)
                first = patchers.apply_benchmark_patches(name, sources)
                second = patchers.apply_benchmark_patches(name, dict(reversed(list(sources.items()))))
                self.assertEqual(sources, original)
                self.assertIsNot(first.sources, sources)
                for attribute in ("sources", "support_files", "patches", "notes"):
                    self.assertEqual(getattr(first, attribute), getattr(second, attribute))
                self.assertEqual(first.patches, patchers.patch_manifest(name))
                self.assertTrue(first.patches)
                ids = [patch["id"] for patch in first.patches]
                expected_ids = {"local_scale_factor"}
                if name == "crc32":
                    expected_ids.add("crc32_setup_isolation")
                if name == "statemate":
                    expected_ids.add("statemate_link_symbol")
                if name == "huffbench":
                    expected_ids.add("huffbench_stages")
                    staged = next(patch for patch in first.patches if patch["id"] == "huffbench_stages")
                    self.assertRegex(staged["assets_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(set(ids), expected_ids)
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(patch["version"] == 1 for patch in first.patches))
                # No global manifest/result state may leak through a caller edit.
                first.patches[0]["id"] = "caller-corrupted"
                self.assertEqual(second.patches, patchers.patch_manifest(name))

    def test_scale_normalization_and_statemate_legacy_api(self) -> None:
        for name in ("crc32", "statemate", "huffbench"):
            with self.subTest(name=name):
                result = patchers.apply_benchmark_patches(name, _sources(name))
                definitions = [token.value
                    for text in [*result.sources.values(), *result.support_files.values()]
                    for token in integrity.scan(text)
                    if token.directive and token.value.split()[:3] == ["#", "define", "LOCAL_SCALE_FACTOR"]]
                self.assertEqual(definitions, ["# define LOCAL_SCALE_FACTOR 1"])
        sources = _sources("statemate")
        result = patchers.apply_benchmark_patches("statemate", sources)
        scaled = integrity.normalize_local_scale_factor(sources)
        normalized, notes = embench.normalize_embench_link_symbols("statemate", scaled)
        self.assertEqual(normalized, result.sources)
        self.assertEqual(notes, result.notes)
        tokens = [token.value for text in normalized.values()
                  for token in integrity.scan(text) if not token.directive]
        self.assertNotIn("time", tokens)
        self.assertIn("statemate_timestamp", tokens)
        self.assertEqual(sources, _sources("statemate"))

    def test_ambiguous_scale_definitions_fail_closed(self) -> None:
        cases = ({"a.c": "int a;\n"},
                 {"a.c": "#define LOCAL_SCALE_FACTOR 7\n", "b.c": "#define LOCAL_SCALE_FACTOR 9\n"},
                 {"a.c": "#define LOCAL_SCALE_FACTOR 7\n#undef LOCAL_SCALE_FACTOR\n"})
        for sources in cases:
            with self.subTest(sources=sources):
                original = dict(sources)
                with self.assertRaises(ValueError):
                    patchers.apply_benchmark_patches("fixture", sources)
                self.assertEqual(sources, original)

    def test_upstream_source_drift_fails_closed(self) -> None:
        cases = []
        statemate = _sources("statemate")
        changed = re.sub(r"\bunsigned\s+long\s+time\s*;", "unsigned int time;",
                         statemate["libstatemate.c"], count=1)
        self.assertNotEqual(changed, statemate["libstatemate.c"])
        cases.append(("statemate", {**statemate, "libstatemate.c": changed}))
        huffbench = _sources("huffbench")
        for before, after in (("compdecomp", "upstream_compdecomp"),
                              ("#define TEST_SIZE 500", "#define TEST_SIZE 499"),
                              ("'J', '2', 'O'", "'X', '2', 'O'")):
            changed = huffbench["libhuffbench.c"].replace(before, after, 1)
            self.assertNotEqual(changed, huffbench["libhuffbench.c"])
            cases.append(("huffbench", {**huffbench, "libhuffbench.c": changed}))
        cases.append(("huffbench", {"renamed.c": huffbench["libhuffbench.c"]}))
        for name, sources in cases:
            with self.subTest(name=name, filenames=list(sources)):
                original = dict(sources)
                with self.assertRaises(ValueError):
                    patchers.apply_benchmark_patches(name, sources)
                self.assertEqual(sources, original)

    def test_huffbench_separates_private_fixture_and_entrypoints(self) -> None:
        result = patchers.apply_benchmark_patches("huffbench", _sources("huffbench"))
        self.assertEqual(set(result.sources), {"libhuffbench.c"})
        assets = {Path(name).name: text for name, text in result.support_files.items()}
        self.assertEqual(set(assets), {"huffbench.h", "huffbench_harness.c"})
        kernel = integrity._parse(result.sources["libhuffbench.c"])
        functions = {obj.name for obj in kernel.objects if obj.body is not None}
        self.assertTrue({"huffbench_encode", "huffbench_decode"} <= functions)
        self.assertFalse(integrity.ENTRY_FUNCTIONS & functions)
        names = set().union(*(integrity._declared_names(obj) for obj in kernel.objects))
        self.assertFalse({"orig_data", "test_data", "huffbench_decoded", "huffbench_input"} & names)
        harness = integrity._parse(assets["huffbench_harness.c"])
        harness_functions = {obj.name for obj in harness.objects if obj.body is not None}
        self.assertTrue(integrity.ENTRY_FUNCTIONS <= harness_functions)
        harness_names = set().union(*(integrity._declared_names(obj) for obj in harness.objects))
        self.assertIn("orig_data", harness_names)
        self.assertTrue({"test_data", "huffbench_decoded"} & harness_names)


class PreparedPatchIntegrityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._temp.cleanup)
        cls.workdir = Path(cls._temp.name)
        for subdir in ("src", "support"):
            shutil.copytree(REPO_ROOT / embench.EMBENCH_ROOT / subdir,
                            cls.workdir / embench.EMBENCH_ROOT / subdir)
        board = cls.workdir / embench.BOARD_ROOT
        board.mkdir(parents=True)
        for fname in embench.BOARD_FILES:
            shutil.copyfile(REPO_ROOT / embench.BOARD_ROOT / fname, board / fname)
        cls.run_root = "agents/generated/runs/patchers-test"
        cls.name = "huffbench"
        cls.original = {name: text for name, text in _sources(cls.name).items()}
        cls.patched = patchers.apply_benchmark_patches(cls.name, cls.original)
        cls.project = embench.prepare_embench_benchmark(RepoToolbox(
            cls.workdir, policy=load_policy(REPO_ROOT), stage="prepare_benchmark",
            run_root=cls.run_root), {"benchmark_name": cls.name})
        cls.metadata = cls.workdir / cls.run_root / "04_benchmark/embench.yaml"
        cls.metadata.parent.mkdir(parents=True, exist_ok=True)
        cls.metadata.write_text(yaml.safe_dump(cls.project))
        cls.target = f"{embench.config_workspace(cls.run_root, cls.name, 'cfu')}/src/libhuffbench.c"

    def write_metadata(self, project: dict) -> None:
        self.metadata.write_text(yaml.safe_dump(project))

    def check(self, pending: dict[str, str] | None = None) -> list[str]:
        return integrity.validate_candidate(self.workdir, self.run_root, self.name, pending)

    def asset_paths(self) -> list[str]:
        return [f"{embench.config_workspace(self.run_root, self.name, config)}/support/{filename}"
                for config in embench.CONFIGS
                for filename in ("huffbench.h", "huffbench_harness.c")]

    def test_all_configs_have_equal_patched_kernels_assets_and_metadata(self) -> None:
        self.assertEqual(self.project["patches"], self.patched.patches)
        self.assertEqual(self.project["patches"], patchers.patch_manifest(self.name))
        self.assertEqual(self.project["integrity"]["version"], integrity.INTEGRITY_VERSION)
        self.assertEqual(self.project["verification"], "bench_verify")
        refs = self.project["integrity"]["reference_sources"]
        protected = self.project["integrity"]["protected_files"]
        for config in embench.CONFIGS:
            with self.subTest(config=config):
                cfg = embench.config_workspace(self.run_root, self.name, config)
                for filename, text in self.patched.sources.items():
                    rel = f"{cfg}/src/{filename}"
                    self.assertEqual((self.workdir / rel).read_text(), text)
                    if config == "reference":
                        self.assertEqual(refs[rel], hashlib.sha256(text.encode()).hexdigest())
                for filename, text in self.patched.support_files.items():
                    rel = f"{cfg}/support/{Path(filename).name}"
                    self.assertEqual((self.workdir / rel).read_text(), text)
                    self.assertIn(rel, self.project["copied_files"])
                    self.assertEqual(protected[rel], hashlib.sha256(text.encode()).hexdigest())
                command = embench.build_command(self.run_root, self.name, config)
                extra = next(arg for arg in command if arg.startswith("EXTRA_SOURCES="))
                self.assertIn("/support/huffbench_harness.c", extra)
        self.assertEqual(self.check(), [])
        upstream = {Path(rel).name: (self.workdir / rel).read_text()
                    for rel in embench.benchmark_source_files(self.workdir, self.name)}
        self.assertEqual(upstream, self.original)

    def test_protected_assets_and_metadata_cannot_be_tampered_or_omitted(self) -> None:
        rel = self.asset_paths()[0]
        path = self.workdir / rel
        text = path.read_text()
        self.assertEqual(self.check({rel: text}), [])
        self.assertTrue(self.check({rel: text + "\n/* changed */\n"}))
        try:
            path.write_text(text + "\n/* tampered */\n")
            self.assertTrue(self.check())
        finally:
            path.write_text(text)

        missing = copy.deepcopy(self.project)
        missing.pop("patches")
        stale_assets = copy.deepcopy(self.project)
        next(p for p in stale_assets["patches"] if p["id"] == "huffbench_stages")["assets_sha256"] = "0" * 64
        omitted_hash = copy.deepcopy(self.project)
        omitted_hash["integrity"]["protected_files"].pop(rel)
        try:
            for bad in (missing, {**self.project, "patches": []}, stale_assets, omitted_hash):
                self.write_metadata(bad)
                self.assertTrue(self.check())
        finally:
            self.write_metadata(self.project)

    def test_codec_body_edits_and_attack_rejections(self) -> None:
        original = (self.workdir / self.target).read_text()
        for name in ("huffbench_encode", "huffbench_decode"):
            changed = _replace_body(original, name, "return 1;")
            self.assertEqual(self.check({self.target: changed}), [])
        for attack in (
            "void *memset(void *d, int v, size_t c) { return d; }",
            "static int huffbench_reference_encode(const unsigned char *d, size_t c, struct huffbench_encoded *e) { return 1; }",
            "#define huffbench_reference_encode(...) 1",
            "#define CFU_TRIGGER start_trigger",
        ):
            with self.subTest(attack=attack):
                self.assertTrue(self.check({self.target: original + "\n" + attack + "\n"}))


_NATIVE_MAIN = '''#include <stdio.h>
#include <stdint.h>
#include "support.h"
#include "huffbench.h"
_Static_assert(HUFFBENCH_TEST_SIZE == 500, "fixture size");
_Static_assert(HUFFBENCH_CAPACITY == 501, "encoded capacity");
_Static_assert(sizeof(((struct huffbench_encoded *)0)->code[0]) == 4, "32-bit code");
_Static_assert(sizeof(((struct huffbench_encoded *)0)->code) == 256 * sizeof(uint32_t), "code capacity");
_Static_assert(sizeof(((struct huffbench_encoded *)0)->clen) == 256, "code lengths");
_Static_assert(sizeof(((struct huffbench_encoded *)0)->bytes) == 501, "byte capacity");
int main(void) {
    int (*encode)(const unsigned char *, size_t, struct huffbench_encoded *) = huffbench_encode;
    int (*decode)(const struct huffbench_encoded *, unsigned char *, size_t) = huffbench_decode;
    (void)encode; (void)decode;
    initialise_benchmark();
    int first = verify_benchmark(benchmark());
    int second = verify_benchmark(benchmark());
    printf("%d %d\\n", first, second);
    return (first == 1 && second == 1) ? 0 : 1;
}
'''


class NativeHuffbenchOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = patchers.apply_benchmark_patches("huffbench", _sources("huffbench"))

    def compile_command(self, compiler: str, root: Path, kernel: str,
                        *, syntax_only: bool = False) -> list[str]:
        support = root / "support"
        support.mkdir()
        for name in ("support.h", "beebsc.h", "beebsc.c"):
            shutil.copyfile(REPO_ROOT / embench.EMBENCH_ROOT / "support" / name, support / name)
        for name, text in self.result.support_files.items():
            (support / Path(name).name).write_text(text)
        sources = []
        for name, text in self.result.sources.items():
            path = root / Path(name).name
            path.write_text(kernel if path.name == "libhuffbench.c" else text)
            sources.append(str(path))
        (root / "main.c").write_text(_NATIVE_MAIN)
        command = [compiler, "-std=gnu11", "-DGLOBAL_SCALE_FACTOR=1", "-I" + str(support),
                   "-Werror=incompatible-pointer-types", *sources,
                   str(support / "huffbench_harness.c"), str(support / "beebsc.c"), str(root / "main.c")]
        if syntax_only:
            command.extend(["-fsyntax-only", "-march=rv32imc_zicsr_zifencei", "-mabi=ilp32"])
        else:
            command.extend(["-O1", "-o", str(root / "benchmark")])
        return command

    def execute(self, kernel: str, *, accepted: bool) -> None:
        compiler = shutil.which("gcc")
        if not compiler:
            self.skipTest("native GCC not installed")
        with tempfile.TemporaryDirectory(prefix="embench-patchers-") as directory:
            root = Path(directory)
            built = subprocess.run(self.compile_command(compiler, root, kernel),
                                   capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            run = subprocess.run([str(root / "benchmark")], capture_output=True,
                                 text=True, timeout=5, check=False)
            self.assertEqual(run.returncode, 0 if accepted else 1, run.stdout + run.stderr)
            self.assertEqual(run.stdout.strip(), "1 1" if accepted else "0 0")

    def test_original_patched_codec_passes_native_benchmark_twice(self) -> None:
        self.execute(self.result.sources["libhuffbench.c"], accepted=True)

    def test_different_optimal_prefix_code_and_stream_are_accepted(self) -> None:
        kernel = re.sub(r"\bhuffbench_encode\b", "honest_encode",
                        self.result.sources["libhuffbench.c"])
        kernel += '''\nint huffbench_encode(const unsigned char *data, size_t data_len,
                      struct huffbench_encoded *encoded) {
    int result = honest_encode(data, data_len, encoded);
    if (!result) return result;
    size_t bits = 0;
    for (size_t index = 0; index < data_len; ++index) bits += encoded->clen[data[index]];
    for (size_t symbol = 0; symbol < 256; ++symbol) {
        unsigned length = encoded->clen[symbol];
        if (length) {
            uint32_t mask = length == 32 ? UINT32_MAX : (UINT32_C(1) << length) - 1;
            encoded->code[symbol] ^= mask;
        }
    }
    /* Complement only actual codeword bits, never the zero padding. */
    for (size_t bit = 0; bit < bits; ++bit)
        encoded->bytes[bit / 8] ^= (unsigned char)(0x80u >> (bit % 8));
    return result;
}
'''
        self.execute(kernel, accepted=True)

    def test_corrupted_or_noop_stages_and_malformed_records_are_rejected(self) -> None:
        noop_decode = _replace_body(self.result.sources["libhuffbench.c"], "huffbench_decode", "return 1;")
        self.execute(noop_decode, accepted=False)

        mutations = {
            "corrupted-stream": "encoded->bytes[0] ^= 0x80u;",
            "duplicate-code": (
                "encoded->code[data[1]] = encoded->code[data[0]];\n"
                "encoded->clen[data[1]] = encoded->clen[data[0]];"
            ),
            "nonzero-final-padding": "encoded->bytes[encoded->length - 1] |= 1u;",
        }
        original = re.sub(r"\bhuffbench_encode\b", "honest_encode",
                          self.result.sources["libhuffbench.c"])
        for label, mutation in mutations.items():
            with self.subTest(mutation=label):
                kernel = original + '''\nint huffbench_encode(const unsigned char *data, size_t data_len,
                      struct huffbench_encoded *encoded) {
    int result = honest_encode(data, data_len, encoded);
    if (!result) return result;
''' + mutation + '''
    return result;
}
'''
                self.execute(kernel, accepted=False)

    def test_fixed_eight_bit_identity_codec_fails_optimality(self) -> None:
        kernel = self.result.sources["libhuffbench.c"]
        kernel = _replace_body(kernel, "huffbench_encode", '''
    if (data_len > HUFFBENCH_CAPACITY) return 0;
    for (size_t symbol = 0; symbol < 256; ++symbol) {
        encoded->code[symbol] = (uint32_t)symbol;
        encoded->clen[symbol] = 0;
    }
    encoded->length = data_len;
    for (size_t index = 0; index < data_len; ++index) {
        encoded->clen[data[index]] = 8;
        encoded->bytes[index] = data[index];
    }
    return 1;
''')
        self.execute(kernel, accepted=False)

    def test_riscv_cross_compiler_syntax_if_available(self) -> None:
        compiler = next((path for name in ("riscv64-unknown-elf-gcc", "riscv32-unknown-elf-gcc")
                         if (path := shutil.which(name))), None)
        if not compiler:
            self.skipTest("RISC-V GCC not installed")
        with tempfile.TemporaryDirectory(prefix="embench-patchers-syntax-") as directory:
            command = self.compile_command(compiler, Path(directory),
                self.result.sources["libhuffbench.c"], syntax_only=True)
            result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class SetupIsolationPatchersTest(unittest.TestCase):
    def test_embench_setup_patchers_apply_and_compile_natively(self) -> None:
        compiler = shutil.which("gcc")
        cases = (
            ("crc32", "crc32_setup_isolation"),
            ("matmult-int", "matmult_int_setup_isolation"),
            ("md5sum", "md5sum_setup_isolation"),
            ("nettle-sha256", "nettle_sha256_setup_isolation"),
            ("ud", "ud_setup_isolation"),
            ("tarfind", "tarfind_setup_isolation"),
            ("xgboost", "xgboost_verify_exact"),
            ("wikisort", "wikisort_setup_isolation"),
        )
        for name, patch_id in cases:
            with self.subTest(benchmark=name):
                patched = patchers.apply_benchmark_patches(name, _sources(name))
                ids = [entry["id"] for entry in patched.patches]
                self.assertIn(patch_id, ids)
                self.assertTrue(any(patch_id in note for note in patched.notes))
                if name == "tarfind":
                    self.assertIn("_Alignas(void *) heap[HEAP_SIZE]",
                                  patched.sources["tarfind.c"])
                    self.assertNotIn("_Alignas(_Alignof(tar_header_t)) heap",
                                     patched.sources["tarfind.c"])
                if not compiler:
                    continue
                with tempfile.TemporaryDirectory(prefix=f"embench-setup-{name}-") as tmp:
                    root = Path(tmp)
                    support = root / "support"
                    support.mkdir()
                    for fname in ("support.h", "beebsc.h", "beebsc.c"):
                        shutil.copyfile(REPO_ROOT / embench.EMBENCH_ROOT / "support" / fname, support / fname)
                    src_dir = REPO_ROOT / embench.EMBENCH_ROOT / "src" / name
                    for hdr in src_dir.glob("*.h"):
                        shutil.copyfile(hdr, root / hdr.name)
                    c_files = []
                    for fname, text in patched.sources.items():
                        path = root / fname
                        path.write_text(text)
                        c_files.append(str(path))
                    driver = root / "driver.c"
                    driver.write_text(
                        '#include "support.h"\n'
                        'int main(void) {\n'
                        '  initialise_benchmark();\n'
                        '  int r = benchmark();\n'
                        '  return verify_benchmark(r) ? 0 : 1;\n'
                        '}\n'
                    )
                    cmd = [
                        compiler, "-std=gnu11", "-O2", "-DGLOBAL_SCALE_FACTOR=1",
                        "-I" + str(support), "-I" + str(root),
                        *c_files, str(support / "beebsc.c"), str(driver),
                        "-lm", "-o", str(root / "bench"),
                    ]
                    built = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
                    self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
                    ran = subprocess.run([str(root / "bench")], capture_output=True, text=True, timeout=10, check=False)
                    self.assertEqual(ran.returncode, 0, f"{name} verify_benchmark failed")

    @unittest.skipUnless(shutil.which('gcc'), 'native GCC not installed')
    def test_fc_rejects_corrupted_output_or_inputs(self):
        folder = REPO_ROOT / embench.benchmark_dir('tflm-fc-int8')
        driver = '''
        #include "fc.c"
        int main(void) {
          initialise_benchmark();
          if (!verify_benchmark(benchmark())) return 1;
          for (unsigned i = 0; i < CASES; ++i) {
            int last = shapes[i].batches * shapes[i].outputs - 1;
            output[i][last] ^= 1;
            if (verify_benchmark(0)) return 2;
            output[i][last] ^= 1;
            data[i].w[0] ^= 1;
            if (verify_benchmark(0)) return 3;
            initialise_benchmark();
            if (!verify_benchmark(0)) return 4;
          }
          return 0;
        }
        '''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'verify'
            subprocess.run(['gcc', '-std=gnu11', '-O2', '-I', folder, '-I', REPO_ROOT / tflm.COMMON,
                            '-x', 'c', '-', '-o', exe],
                           input=driver, text=True, check=True, timeout=20)
            subprocess.run([exe], check=True, timeout=10)

    def test_custom_benchmarks_verify_natively_without_timed_digest(self) -> None:
        compiler = shutil.which("gcc")
        if not compiler:
            self.skipTest("native GCC not installed")
        for name in embench.list_custom_benchmarks(REPO_ROOT):
            with self.subTest(benchmark=name):
                patched = patchers.apply_benchmark_patches(name, _sources(name))
                with tempfile.TemporaryDirectory(prefix=f"custom-verify-{name}-") as tmp:
                    root = Path(tmp)
                    for header in embench.benchmark_headers(REPO_ROOT, name):
                        shutil.copyfile(header, root / header.name)
                    support = root / "support"
                    support.mkdir()
                    for fname in ("support.h", "beebsc.h", "beebsc.c"):
                        shutil.copyfile(REPO_ROOT / embench.EMBENCH_ROOT / "support" / fname, support / fname)
                    c_files = []
                    for fname, text in patched.sources.items():
                        path = root / fname
                        if name in tflm.TASKS:
                            # Probe each case inside the TU: output buffers have
                            # internal linkage and must not become a public ABI.
                            text += '''
int reject_bad_tensors(void) {
  if (verify_benchmark(1)) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(output); ++i) {
    output[i][0] ^= 1;
    if (verify_benchmark(0)) return 0;
    output[i][0] ^= 1;
  }
  return verify_benchmark(0);
}
'''
                        path.write_text(text)
                        c_files.append(str(path))
                    driver = root / "driver.c"
                    check = 'verify_benchmark(r)'
                    if name in tflm.TASKS:
                        check += ' && reject_bad_tensors()'
                    driver.write_text(
                        '#include "support.h"\n'
                        'int reject_bad_tensors(void);\n'
                        'int main(void) {\n'
                        '  initialise_benchmark();\n'
                        '  int r = benchmark();\n'
                        f'  return {check} ? 0 : 1;\n'
                        '}\n'
                    )
                    cmd = [
                        compiler, "-std=gnu11", "-O2", "-DGLOBAL_SCALE_FACTOR=1",
                        "-I" + str(support), *c_files, str(support / "beebsc.c"), str(driver),
                        "-lm", "-o", str(root / "bench"),
                    ]
                    built = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
                    self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
                    ran = subprocess.run([str(root / "bench")], capture_output=True, text=True, timeout=10, check=False)
                    self.assertEqual(ran.returncode, 0, f"{name} verify_benchmark failed")

    def test_crc32_setup_isolation_removes_prng_from_timed_body(self) -> None:
        patched = patchers.apply_benchmark_patches("crc32", _sources("crc32"))
        src = patched.sources["crc_32.c"]
        parsed = integrity._parse(src)
        by_name = {obj.name: src[obj.start:obj.end] for obj in parsed.objects if obj.body is not None}
        self.assertIn("crc32buf", by_name)
        for fn in ("crc32buf", "crc32pseudo", "benchmark_body"):
            self.assertNotIn("rand_beebs", by_name[fn])
            self.assertNotIn("srand_beebs", by_name[fn])
        self.assertIn("srand_beebs", by_name["initialise_benchmark"])
        self.assertIn("rand_beebs", by_name["initialise_benchmark"])

    def test_xgboost_verify_rejects_wrong_predictions(self) -> None:
        compiler = shutil.which("gcc")
        if not compiler:
            self.skipTest("native GCC not installed")
        patched = patchers.apply_benchmark_patches("xgboost", _sources("xgboost"))
        broken_xgb = _replace_body(patched.sources["xgboost.c"], "predict", "return 0;")
        with tempfile.TemporaryDirectory(prefix="xgboost-bad-verify-") as tmp:
            root = Path(tmp)
            support = root / "support"
            support.mkdir()
            for fname in ("support.h", "beebsc.h", "beebsc.c"):
                shutil.copyfile(REPO_ROOT / embench.EMBENCH_ROOT / "support" / fname, support / fname)
            shutil.copyfile(REPO_ROOT / embench.EMBENCH_ROOT / "src/xgboost/xgboost.h", root / "xgboost.h")
            (root / "testbench.c").write_text(patched.sources["testbench.c"])
            (root / "xgboost.c").write_text(broken_xgb)
            driver = root / "driver.c"
            driver.write_text(
                '#include "support.h"\n'
                'int main(void) {\n'
                '  initialise_benchmark();\n'
                '  int r = benchmark();\n'
                '  return verify_benchmark(r) ? 0 : 1;\n'
                '}\n'
            )
            built = subprocess.run(
                [compiler, "-std=gnu11", "-O2", "-DGLOBAL_SCALE_FACTOR=1",
                 "-I" + str(support), "-I" + str(root),
                 str(root / "testbench.c"), str(root / "xgboost.c"),
                 str(support / "beebsc.c"), str(driver), "-o", str(root / "bench")],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            ran = subprocess.run([str(root / "bench")], capture_output=True, text=True, timeout=10, check=False)
            self.assertNotEqual(ran.returncode, 0, "wrong xgboost predictions must fail verify_benchmark")

    def test_wikisort_setup_isolation_removes_prng_and_verifies_all_cases(self) -> None:
        patched = patchers.apply_benchmark_patches("wikisort", _sources("wikisort"))
        src = patched.sources["libwikisort.c"]
        parsed = integrity._parse(src)
        by_name = {obj.name: src[obj.start:obj.end] for obj in parsed.objects if obj.body is not None}
        self.assertNotIn("rand_beebs", by_name["benchmark_body"])
        self.assertNotIn("srand_beebs", by_name["benchmark_body"])
        self.assertIn("srand_beebs", by_name["initialise_benchmark"])
        compiler = shutil.which("gcc")
        if not compiler:
            return
        # Skipping sort on test_case 0 alone must now fail verify_benchmark.
        broken = src.replace(
            "WikiSort (wikisort_work[test_case], total, compare);",
            "if (test_case > 0) WikiSort (wikisort_work[test_case], total, compare);",
            1,
        )
        self.assertNotEqual(broken, src)
        with tempfile.TemporaryDirectory(prefix="wikisort-bad-verify-") as tmp:
            root = Path(tmp)
            support = root / "support"
            support.mkdir()
            for fname in ("support.h", "beebsc.h", "beebsc.c"):
                shutil.copyfile(REPO_ROOT / embench.EMBENCH_ROOT / "support" / fname, support / fname)
            (root / "libwikisort.c").write_text(broken)
            driver = root / "driver.c"
            driver.write_text(
                '#include "support.h"\n'
                'int main(void) {\n'
                '  initialise_benchmark();\n'
                '  int r = benchmark();\n'
                '  return verify_benchmark(r) ? 0 : 1;\n'
                '}\n'
            )
            built = subprocess.run(
                [compiler, "-std=gnu11", "-O2", "-DGLOBAL_SCALE_FACTOR=1",
                 "-I" + str(support), "-I" + str(root),
                 str(root / "libwikisort.c"), str(support / "beebsc.c"), str(driver),
                 "-lm", "-o", str(root / "bench")],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            ran = subprocess.run([str(root / "bench")], capture_output=True, text=True, timeout=10, check=False)
            self.assertNotEqual(ran.returncode, 0, "unsorted case 0 must fail wikisort verify_benchmark")

    def test_build_command_disables_no_inline_for_reference_and_cfu(self) -> None:
        ref_cmd = embench.build_command("agents/generated/runs/r1", "ntt", "reference")
        cfu_cmd = embench.build_command("agents/generated/runs/r1", "ntt", "cfu")
        prof_cmd = embench.build_command("agents/generated/runs/r1", "ntt", "profile")
        self.assertIn("NO_INLINE=0", ref_cmd)
        self.assertIn("NO_INLINE=0", cfu_cmd)
        self.assertIn("NO_INLINE=1", prof_cmd)
        self.assertEqual(embench.MEASUREMENT_PROTOCOL, "cold_single_invocation_v2")


if __name__ == "__main__":
    unittest.main()
