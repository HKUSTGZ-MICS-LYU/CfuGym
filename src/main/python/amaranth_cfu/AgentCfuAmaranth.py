# SPDX-License-Identifier: MIT
"""AgentCfuAmaranth - Editable Amaranth 0.5 CFU datapath surface for CfuGym.

This file is the ONLY hardware file edited in `--hw-lang amaranth` mode.
Agent runs never edit this repository copy directly: each run seeds an
isolated workspace copy under
  agents/generated/runs/<run_id>/workspace/design/AgentCfuAmaranth.py
and compiles it to Verilog via `src/main/python/amaranth_cfu/emit_agent_cfu_amaranth.py`
before feeding it into `AgentCfuVerilogHost` (`GenAgentCfu` / `MiCoSocGen` / `MiCoSocSim`).

Design style closely matches upstream CFU-Playground (`amaranth_cfu`):
  - Define one or more `InstructionBase` subclasses implementing `elab(self, m)`.
  - Map `funct3` (0..7) to instruction instances in `Cfu.elab_instructions(self, m)`
    (or `simple_cfu({...})`), and return the top-level CFU from `make_cfu(params=None)`.
  - Decode BOTH `funct3` (via the dispatch table) and `self.funct7` (sub-op) inside
    each instruction; call `self.signal_error(m)` (or set `self.error.eq(1)` with
    `self.done.eq(1)`) on unsupported `funct7` values so the CPU sticky CSR 0x801
    records invalid commands.
  - For memory-intensive workloads (`params.with_mem` is True), subclass `Cfu` or
    `CfuBase` and drive `self.lsu` (`cmd_load`, `cmd_store`, `cmd_addr`,
    `cmd_last_beat`, `cmd_ready`, `load_valid`, `load_index`, `load_data`,
    `store_index`, `store_data`, `done`, `error`, `busy`).
  - For on-chip buffers >= 256 B, prefer Amaranth 0.5 `amaranth.lib.memory.Memory`
    (synchronous read port) over huge multi-port register arrays so Vivado infers
    BRAM/LUTRAM cleanly.
"""

from amaranth import *
from AgentCfuAmaranthLib import (
    Cfu,
    CfuBase,
    CfuParameters,
    InstructionBase,
    SimpleElaboratable,
    all_words,
    simple_cfu,
    tree_sum,
)


class ComputeInstruction(InstructionBase):
    """Placeholder funct3=1 compute instruction (replace with workload kernel)."""

    def __init__(self, scalar_cfg: Signal):
        super().__init__()
        self.scalar_cfg = scalar_cfg

    def elab(self, m: Module):
        # Single-cycle combinational response (or use m.FSM() / m.d.sync for multi-cycle).
        with m.Switch(self.funct7):
            with m.Case(0):
                m.d.comb += [
                    self.output.eq(self.in0 + self.in1 + self.scalar_cfg),
                    self.done.eq(1),
                ]
            with m.Default():
                self.signal_error(m)


class ConfigInstruction(InstructionBase):
    """Placeholder funct3=2 configuration instruction (writes shared scalar_cfg)."""

    def __init__(self, scalar_cfg: Signal):
        super().__init__()
        self.scalar_cfg = scalar_cfg

    def elab(self, m: Module):
        with m.Switch(self.funct7):
            with m.Case(0):
                with m.If(self.start):
                    m.d.sync += self.scalar_cfg.eq(self.in0)
                m.d.comb += [
                    self.output.eq(self.in0),
                    self.done.eq(1),
                ]
            with m.Default():
                self.signal_error(m)


class AgentCfuAmaranth(Cfu):
    """Top-level CFU module (CFU-Playground `Cfu` subclass with CfuGym `self.lsu`)."""

    def elab_instructions(self, m: Module):
        scalar_cfg = Signal(32)

        m.submodules.compute = compute = ComputeInstruction(scalar_cfg)
        m.submodules.config = config = ConfigInstruction(scalar_cfg)

        return {
            1: compute,
            2: config,
        }


def make_cfu(params: CfuParameters | None = None):
    """Entry point called by `emit_agent_cfu_amaranth.py`."""
    return AgentCfuAmaranth(params=params)
