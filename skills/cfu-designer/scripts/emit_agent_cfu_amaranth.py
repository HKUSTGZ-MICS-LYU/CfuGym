#!/usr/bin/env python3
"""Compile an AgentCfuAmaranth.py design into an AgentCfuVerilog.v file.

This script bridges `--hw-lang amaranth` into CfuGym's existing
`AgentCfuVerilogHost` / `--agent-cfu-verilog` pipeline without touching any
Scala/SpinalHDL code:

  1. AST-validates the editable Amaranth source (blocks unsafe OS/IO imports
     and dynamic execution primitives).
  2. Imports the source with `AgentCfuAmaranthLib` (and upstream alias
     `amaranth_cfu`) available, then invokes `make_cfu(params)` (or `make_cfu()`).
  3. Elaborates the Amaranth design to Verilog-2005 via
     `amaranth.back.verilog.convert(..., name="AgentCfuAmaranthCore",
     strip_internal_attrs=True)`.
  4. Emits a thin parameterized `module AgentCfuVerilog #( ... ) (...)` wrapper
     around `AgentCfuAmaranthCore` so `AgentCfuVerilogHost` instantiates it
     identically to hand-written Verilog.
"""

from __future__ import annotations

import argparse
import ast
import inspect
from pathlib import Path
import re
import sys
import types


REPO_ROOT = Path(__file__).resolve().parents[3]
AMARANTH_CFU_DIR = REPO_ROOT / "src" / "main" / "python" / "amaranth_cfu"

ALLOWED_IMPORT_ROOTS = frozenset({
    "amaranth",
    "amaranth_cfu",
    "AgentCfuAmaranthLib",
    "math",
    "functools",
    "itertools",
    "dataclasses",
    "typing",
    "enum",
    "collections",
    "operator",
    "__future__",
})

FORBIDDEN_CALLS = frozenset({
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
})


def validate_amaranth_ast(source_text: str, source_path: str) -> None:
    """Reject unsafe imports or dynamic execution calls before loading user RTL."""
    try:
        tree = ast.parse(source_text, filename=source_path)
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in {source_path}:{exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORT_ROOTS:
                    raise ValueError(
                        f"Disallowed import `{alias.name}` in {source_path}:{node.lineno}; "
                        f"allowed roots: {sorted(ALLOWED_IMPORT_ROOTS)}"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ValueError(
                    f"Relative imports are not allowed in {source_path}:{node.lineno}"
                )
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                raise ValueError(
                    f"Disallowed import `from {node.module}` in {source_path}:{node.lineno}; "
                    f"allowed roots: {sorted(ALLOWED_IMPORT_ROOTS)}"
                )
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_CALLS:
                raise ValueError(
                    f"Disallowed call `{fn.id}()` in {source_path}:{node.lineno}"
                )
            if isinstance(fn, ast.Attribute) and fn.attr in FORBIDDEN_CALLS:
                raise ValueError(
                    f"Disallowed attribute call `.{fn.attr}()` in {source_path}:{node.lineno}"
                )


def _load_platform_lib() -> types.ModuleType:
    lib_path = AMARANTH_CFU_DIR / "AgentCfuAmaranthLib.py"
    if not lib_path.is_file():
        raise FileNotFoundError(f"Missing read-only Amaranth platform library: {lib_path}")
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(AMARANTH_CFU_DIR) not in sys.path:
            sys.path.insert(0, str(AMARANTH_CFU_DIR))
        import AgentCfuAmaranthLib  # type: ignore
    finally:
        sys.dont_write_bytecode = prev_dont_write

    # Register CFU-Playground's upstream package name as an alias so idioms like
    # `from amaranth_cfu import InstructionBase, Cfu, simple_cfu` work seamlessly.
    sys.modules.setdefault("amaranth_cfu", AgentCfuAmaranthLib)
    return AgentCfuAmaranthLib


def _load_user_module(src_path: Path, source_text: str) -> types.ModuleType:
    module = types.ModuleType("agent_cfu_amaranth_user")
    module.__file__ = str(src_path)
    code = compile(source_text, str(src_path), "exec")
    exec(code, module.__dict__)
    return module


def _instantiate_cfu(module: types.ModuleType, params) -> object:
    make_fn = getattr(module, "make_cfu", None)
    if not callable(make_fn):
        raise ValueError(
            "AgentCfuAmaranth.py must define a callable `make_cfu(params=None)` entry point"
        )
    sig = inspect.signature(make_fn)
    positional = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in sig.parameters.values()
    )
    if positional or has_varargs:
        return make_fn(params)
    return make_fn()


_LSU_OUTPUT_DEFAULTS = (
    ("lsu_cmd_load", "1'b0"),
    ("lsu_cmd_store", "1'b0"),
    ("lsu_cmd_addr", "{ADDR_WIDTH{1'b0}}"),
    ("lsu_cmd_last_beat", "{BEAT_INDEX_W{1'b0}}"),
    ("lsu_store_data", "{BUS_XLEN{1'b0}}"),
)


def _core_header(core_verilog: str) -> str:
    m = re.search(r"module\s+AgentCfuAmaranthCore\b.*?;(?P<body>.*?)\bendmodule\b", core_verilog, re.S)
    return m.group("body") if m else core_verilog


def _is_core_output(core_body: str, port_name: str) -> bool:
    return bool(re.search(rf"^\s*output\b[^;]*\b{re.escape(port_name)}\s*;", core_body, re.M))


def _is_core_port(core_verilog: str, port_name: str) -> bool:
    m = re.search(r"module\s+AgentCfuAmaranthCore\s*\((?P<ports>[^)]*)\)", core_verilog, re.S)
    if not m:
        return True
    tokens = {tok.strip() for tok in m.group("ports").split(",")}
    return port_name in tokens


def _build_parameterized_wrapper(core_verilog: str, params) -> str:
    """Wrap Amaranth's concrete `AgentCfuAmaranthCore` in `AgentCfuVerilog`."""
    core_body = _core_header(core_verilog)
    extra_assigns: list[str] = []
    lsu_connections: list[str] = []
    for port_name, zero_expr in _LSU_OUTPUT_DEFAULTS:
        if _is_core_output(core_body, port_name):
            lsu_connections.append(f"        .{port_name:17s} ({port_name}),")
        else:
            extra_assigns.append(f"    assign {port_name} = {zero_expr};")
            if _is_core_port(core_verilog, port_name):
                lsu_connections.append(f"        .{port_name:17s} ({zero_expr}),")
    assign_block = ("\n".join(extra_assigns) + "\n\n") if extra_assigns else ""
    lsu_conn_map = {
        port_name: line
        for (port_name, _), line in zip(
            _LSU_OUTPUT_DEFAULTS,
            [
                next((l for l in lsu_connections if f".{p:17s}" in l), "")
                for p, _ in _LSU_OUTPUT_DEFAULTS
            ],
        )
    }
    conn_lines = [
        "        .clk               (clk),",
        "        .reset             (reset),",
        "        .cmd_valid         (cmd_valid),",
        "        .cmd_ready         (cmd_ready),",
        "        .cmd_function_id   (cmd_function_id),",
        "        .cmd_funct7        (cmd_funct7),",
        "        .cmd_raw_insn      (cmd_raw_insn),",
        "        .cmd_inputs_0      (cmd_inputs_0),",
        "        .cmd_inputs_1      (cmd_inputs_1),",
        "        .cmd_state_index   (cmd_state_index),",
        "        .cmd_cfu_index     (cmd_cfu_index),",
        "        .rsp_valid         (rsp_valid),",
        "        .rsp_ready         (rsp_ready),",
        "        .rsp_outputs_0     (rsp_outputs_0),",
        "        .rsp_status        (rsp_status),",
        lsu_conn_map["lsu_cmd_load"],
        lsu_conn_map["lsu_cmd_store"],
        lsu_conn_map["lsu_cmd_addr"],
        lsu_conn_map["lsu_cmd_last_beat"],
        "        .lsu_cmd_ready     (lsu_cmd_ready),",
        "        .lsu_load_valid    (lsu_load_valid),",
        "        .lsu_load_last     (lsu_load_last),",
        "        .lsu_load_index    (lsu_load_index),",
        "        .lsu_load_data     (lsu_load_data),",
        "        .lsu_store_index   (lsu_store_index),",
        lsu_conn_map["lsu_store_data"],
        "        .lsu_done          (lsu_done),",
        "        .lsu_error         (lsu_error),",
        "        .lsu_busy          (lsu_busy)",
    ]
    conn_block = "\n".join(line for line in conn_lines if line)
    return f"""// Auto-generated from AgentCfuAmaranth.py by emit_agent_cfu_amaranth.py.
// Do not edit directly; edit AgentCfuAmaranth.py instead.

/* verilator lint_off WIDTHEXPAND */
/* verilator lint_off WIDTHTRUNC */
/* verilator lint_off CASEINCOMPLETE */
{core_verilog.strip()}
/* verilator lint_on CASEINCOMPLETE */
/* verilator lint_on WIDTHTRUNC */
/* verilator lint_on WIDTHEXPAND */

module AgentCfuVerilog #(
    parameter integer CPU_XLEN       = {params.cpu_xlen},
    parameter integer BUS_XLEN       = {params.bus_xlen},
    parameter integer VLEN           = {params.vlen},
    parameter integer REG_DEPTH      = {params.reg_depth},
    parameter integer SCALAR_DEPTH   = {params.scalar_depth},
    parameter integer ADDR_WIDTH     = {params.addr_width},
    parameter integer BEAT_COUNT     = {params.beat_count},
    parameter integer BEAT_INDEX_W   = {params.beat_index_w},
    parameter integer REG_INDEX_W    = {params.reg_index_w},
    parameter integer SCALAR_INDEX_W = {params.scalar_index_w},
    parameter integer WITH_MEM       = {1 if params.with_mem else 0},
    parameter integer WITH_LOAD      = {1 if params.with_load else 0},
    parameter integer WITH_STORE     = {1 if params.with_store else 0}
) (
    input  wire                      clk,
    input  wire                      reset,

    input  wire                      cmd_valid,
    output wire                      cmd_ready,
    input  wire [2:0]                cmd_function_id,
    input  wire [6:0]                cmd_funct7,
    input  wire [31:0]               cmd_raw_insn,
    input  wire [CPU_XLEN-1:0]       cmd_inputs_0,
    input  wire [CPU_XLEN-1:0]       cmd_inputs_1,
    input  wire [2:0]                cmd_state_index,
    input  wire [3:0]                cmd_cfu_index,

    output wire                      rsp_valid,
    input  wire                      rsp_ready,
    output wire [CPU_XLEN-1:0]       rsp_outputs_0,
    output wire [2:0]                rsp_status,

    output wire                      lsu_cmd_load,
    output wire                      lsu_cmd_store,
    output wire [ADDR_WIDTH-1:0]     lsu_cmd_addr,
    output wire [BEAT_INDEX_W-1:0]   lsu_cmd_last_beat,
    input  wire                      lsu_cmd_ready,

    input  wire                      lsu_load_valid,
    input  wire                      lsu_load_last,
    input  wire [BEAT_INDEX_W-1:0]   lsu_load_index,
    input  wire [BUS_XLEN-1:0]       lsu_load_data,

    input  wire [BEAT_INDEX_W-1:0]   lsu_store_index,
    output wire [BUS_XLEN-1:0]       lsu_store_data,
    input  wire                      lsu_done,
    input  wire                      lsu_error,
    input  wire                      lsu_busy
);
{assign_block}    AgentCfuAmaranthCore u_amaranth_core (
{conn_block}
    );
endmodule
"""


def emit_verilog(src_path: Path, out_path: Path, params) -> str:
    source_text = src_path.read_text(encoding="utf-8")
    if not source_text.strip():
        raise ValueError(f"Amaranth source file is empty: {src_path}")
    validate_amaranth_ast(source_text, str(src_path))

    lib = _load_platform_lib()
    user_mod = _load_user_module(src_path, source_text)
    cfu = _instantiate_cfu(user_mod, params)
    if not isinstance(cfu, lib.CfuBase):
        raise ValueError(
            "make_cfu() must return an instance of `Cfu` or `CfuBase` from AgentCfuAmaranthLib"
        )

    from amaranth.back import verilog as amaranth_verilog

    core_v = amaranth_verilog.convert(
        cfu,
        name="AgentCfuAmaranthCore",
        ports=cfu.ports,
        strip_internal_attrs=True,
    )
    wrapped = _build_parameterized_wrapper(core_v, cfu.params)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(wrapped, encoding="utf-8")
    return wrapped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emit AgentCfuVerilog.v from an AgentCfuAmaranth.py design."
    )
    parser.add_argument("--src", required=True, help="Path to AgentCfuAmaranth.py")
    parser.add_argument("--out", required=True, help="Output path for AgentCfuVerilog.v")
    parser.add_argument("--vlen", type=int, default=256)
    parser.add_argument("--bus-width", type=int, default=32)
    parser.add_argument("--reg-depth", type=int, default=2)
    parser.add_argument("--scalar-depth", type=int, default=4)
    parser.add_argument("--no-tilelink", action="store_true")
    parser.add_argument("--no-load", action="store_true")
    parser.add_argument("--no-store", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lib = _load_platform_lib()
    with_mem = not args.no_tilelink
    params = lib.CfuParameters(
        cpu_xlen=32,
        bus_xlen=args.bus_width,
        vlen=args.vlen,
        reg_depth=args.reg_depth,
        scalar_depth=args.scalar_depth,
        addr_width=32,
        with_mem=with_mem,
        with_load=with_mem and (not args.no_load),
        with_store=with_mem and (not args.no_store),
    )
    try:
        emit_verilog(Path(args.src), Path(args.out), params)
    except Exception as exc:
        print(f"ERROR: amaranth emit failed: {exc}", file=sys.stderr)
        return 1
    print(f"AMARANTH_EMIT_OK src={args.src} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
