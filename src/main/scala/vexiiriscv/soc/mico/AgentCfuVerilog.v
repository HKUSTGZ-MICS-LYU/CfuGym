// SPDX-License-Identifier: MIT
//
// AgentCfuVerilog - Editable Verilog-2005 CFU datapath surface for CfuGym.
//
// This file is the ONLY hardware file edited in `--hw-lang verilog` mode.
// Agent runs never edit this repository copy directly: each run seeds an
// isolated workspace copy under
//   agents/generated/runs/<run_id>/workspace/design/AgentCfuVerilog.v
// and passes it to MiCoSocGen / MiCoSocSim / GenAgentCfu via
// `--agent-cfu-verilog`.
//
// Keep the top module name (`AgentCfuVerilog`), parameter list, and port list
// intact. Helper submodules may be declared in this same file.
//
// Protocol summary:
//   - Command handshake: a request is accepted on `(cmd_valid && cmd_ready)`.
//     Decode BOTH `cmd_function_id` (funct3, 0..7) and `cmd_funct7`
//     (raw_insn[31:25], 0..127).
//   - Response handshake: every accepted command MUST eventually produce one
//     response (`rsp_valid && rsp_ready`). Return `rsp_status = 3'b000` on
//     success, or `rsp_status = 3'b001` on error / unsupported (funct3, funct7)
//     pair (non-zero status latches the CPU sticky CSR 0x801).
//   - Memory interface (CfuLsu bridge, active when WITH_MEM == 1):
//     Pulse `lsu_cmd_load` or `lsu_cmd_store` for 1 cycle while `lsu_cmd_ready`
//     is high, driving byte-aligned `lsu_cmd_addr` and `lsu_cmd_last_beat`
//     (0 = single 32-bit word, BEAT_COUNT-1 = full VLEN vector).
//     * Load beats arrive when `lsu_load_valid` is high (`lsu_load_index`,
//       `lsu_load_data`, `lsu_load_last`).
//     * Store data is read combinationally by `lsu_store_index` -> `lsu_store_data`.
//     * Completion is signaled by 1-cycle pulse `lsu_done` (with `lsu_error`).

module AgentCfuVerilog #(
    parameter integer CPU_XLEN       = 32,
    parameter integer BUS_XLEN       = 32,
    parameter integer VLEN           = 256,
    parameter integer REG_DEPTH      = 2,
    parameter integer SCALAR_DEPTH   = 4,
    parameter integer ADDR_WIDTH     = 32,
    parameter integer BEAT_COUNT     = (VLEN / BUS_XLEN),
    parameter integer BEAT_INDEX_W   = 3,
    parameter integer REG_INDEX_W    = 1,
    parameter integer SCALAR_INDEX_W = 2,
    parameter integer WITH_MEM       = 1,
    parameter integer WITH_LOAD      = 1,
    parameter integer WITH_STORE     = 1
) (
    input  wire                      clk,
    input  wire                      reset,

    // CPU -> CFU command stream (CfuBus.cmd)
    input  wire                      cmd_valid,
    output wire                      cmd_ready,
    input  wire [2:0]                cmd_function_id, // funct3 (0..7)
    input  wire [6:0]                cmd_funct7,      // raw_insn[31:25] (0..127)
    input  wire [31:0]               cmd_raw_insn,
    input  wire [CPU_XLEN-1:0]       cmd_inputs_0,    // X[rs1] value
    input  wire [CPU_XLEN-1:0]       cmd_inputs_1,    // X[rs2] value
    input  wire [2:0]                cmd_state_index, // CSR state_index
    input  wire [3:0]                cmd_cfu_index,   // CSR cfu_index

    // CFU -> CPU response stream (CfuBus.rsp)
    output wire                      rsp_valid,
    input  wire                      rsp_ready,
    output wire [CPU_XLEN-1:0]       rsp_outputs_0,   // CPU rd writeback value
    output wire [2:0]                rsp_status,      // 3'b000 = OK, 3'b001 = error

    // Simplified CfuLsu memory interface (bridged to TileLink-UL in AgentCfu host)
    output reg                       lsu_cmd_load,
    output reg                       lsu_cmd_store,
    output reg  [ADDR_WIDTH-1:0]     lsu_cmd_addr,
    output reg  [BEAT_INDEX_W-1:0]   lsu_cmd_last_beat,
    input  wire                      lsu_cmd_ready,

    input  wire                      lsu_load_valid,
    input  wire                      lsu_load_last,
    input  wire [BEAT_INDEX_W-1:0]   lsu_load_index,
    input  wire [BUS_XLEN-1:0]       lsu_load_data,

    input  wire [BEAT_INDEX_W-1:0]   lsu_store_index,
    output reg  [BUS_XLEN-1:0]       lsu_store_data,
    input  wire                      lsu_done,
    input  wire                      lsu_error,
    input  wire                      lsu_busy
);

    // -------------------------------------------------------------------------
    // Local constants (default AgentCfuFunction encodings)
    // -------------------------------------------------------------------------
    localparam [2:0] FUNC_COMPUTE = 3'd1;
    localparam [2:0] FUNC_CONFIG  = 3'd2;
    localparam [2:0] FUNC_LOAD    = 3'd4;
    localparam [2:0] FUNC_STORE   = 3'd5;

    localparam [1:0] ST_IDLE  = 2'd0;
    localparam [1:0] ST_LOAD  = 2'd1;
    localparam [1:0] ST_STORE = 2'd2;

    localparam [31:0] FULL_LAST_BEAT_32 = (BEAT_COUNT > 0) ? (BEAT_COUNT - 1) : 0;
    localparam [BEAT_INDEX_W-1:0] FULL_LAST_BEAT = FULL_LAST_BEAT_32[BEAT_INDEX_W-1:0];

    // -------------------------------------------------------------------------
    // Architectural state: response buffer, vector RF, local scalar RF, FSM
    // -------------------------------------------------------------------------
    reg [1:0]          state;
    reg                rsp_pending;
    reg [CPU_XLEN-1:0] rsp_data_reg;
    reg [2:0]          rsp_status_reg;

    reg [VLEN-1:0]     vector_regs [0:REG_DEPTH-1];
    reg [BUS_XLEN-1:0] scalar_regs [0:SCALAR_DEPTH-1];

    reg [REG_INDEX_W-1:0] load_dst_reg;
    reg [REG_INDEX_W-1:0] store_src_reg;

    wire [REG_INDEX_W-1:0] raw_rs2_slot = cmd_raw_insn[20 +: REG_INDEX_W];

    // -------------------------------------------------------------------------
    // Decode & command acceptance
    // -------------------------------------------------------------------------
    wire is_compute = (cmd_function_id == FUNC_COMPUTE) && (cmd_funct7 == 7'd0);
    wire is_config  = (cmd_function_id == FUNC_CONFIG)  && (cmd_funct7 == 7'd0);
    wire is_load    = (WITH_MEM != 0) && (WITH_LOAD  != 0) &&
                      (cmd_function_id == FUNC_LOAD)    && (cmd_funct7 == 7'd0);
    wire is_store   = (WITH_MEM != 0) && (WITH_STORE != 0) &&
                      (cmd_function_id == FUNC_STORE)   && (cmd_funct7 == 7'd0);

    wire mem_op_ready = (!(is_load || is_store)) || lsu_cmd_ready;
    assign cmd_ready  = (state == ST_IDLE) && !rsp_pending && mem_op_ready;

    wire cmd_fire = cmd_valid && cmd_ready;
    wire rsp_fire = rsp_valid && rsp_ready;

    assign rsp_valid     = rsp_pending;
    assign rsp_outputs_0 = rsp_data_reg;
    assign rsp_status    = rsp_status_reg;

    // -------------------------------------------------------------------------
    // Combinational LSU command & store-beat mux
    // -------------------------------------------------------------------------
    always @(*) begin
        lsu_cmd_load      = 1'b0;
        lsu_cmd_store     = 1'b0;
        lsu_cmd_addr      = cmd_inputs_0[ADDR_WIDTH-1:0];
        lsu_cmd_last_beat = FULL_LAST_BEAT;
        lsu_store_data    = vector_regs[store_src_reg][lsu_store_index * BUS_XLEN +: BUS_XLEN];

        if (cmd_fire) begin
            if (is_load) begin
                lsu_cmd_load = 1'b1;
            end else if (is_store) begin
                lsu_cmd_store = 1'b1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Sequential datapath & FSM
    // -------------------------------------------------------------------------
    integer i;
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state          <= ST_IDLE;
            rsp_pending    <= 1'b0;
            rsp_data_reg   <= {CPU_XLEN{1'b0}};
            rsp_status_reg <= 3'b000;
            load_dst_reg   <= {REG_INDEX_W{1'b0}};
            store_src_reg  <= {REG_INDEX_W{1'b0}};
            for (i = 0; i < REG_DEPTH; i = i + 1) begin
                vector_regs[i] <= {VLEN{1'b0}};
            end
            for (i = 0; i < SCALAR_DEPTH; i = i + 1) begin
                scalar_regs[i] <= {BUS_XLEN{1'b0}};
            end
        end else begin
            if (rsp_fire) begin
                rsp_pending <= 1'b0;
            end

            // Capture incoming vector load beats from CfuLsu
            if ((WITH_MEM != 0) && (WITH_LOAD != 0) && lsu_load_valid) begin
                vector_regs[load_dst_reg][lsu_load_index * BUS_XLEN +: BUS_XLEN] <= lsu_load_data;
            end

            case (state)
                ST_IDLE: begin
                    if (cmd_fire) begin
                        if (is_compute) begin
                            // Default placeholder: replace with contracted compute datapath.
                            rsp_data_reg   <= {CPU_XLEN{1'b0}};
                            rsp_status_reg <= 3'b000;
                            rsp_pending    <= 1'b1;
                        end else if (is_config) begin
                            // Default placeholder: replace with contracted config logic.
                            rsp_data_reg   <= {CPU_XLEN{1'b0}};
                            rsp_status_reg <= 3'b000;
                            rsp_pending    <= 1'b1;
                        end else if (is_load) begin
                            load_dst_reg <= raw_rs2_slot;
                            state        <= ST_LOAD;
                        end else if (is_store) begin
                            store_src_reg <= raw_rs2_slot;
                            state         <= ST_STORE;
                        end else begin
                            // Unsupported (funct3, funct7) -> report error status (CSR 0x801).
                            rsp_data_reg   <= {CPU_XLEN{1'b0}};
                            rsp_status_reg <= 3'b001;
                            rsp_pending    <= 1'b1;
                        end
                    end
                end

                ST_LOAD: begin
                    if (lsu_done) begin
                        rsp_data_reg   <= {CPU_XLEN{1'b0}};
                        rsp_status_reg <= lsu_error ? 3'b001 : 3'b000;
                        rsp_pending    <= 1'b1;
                        state          <= ST_IDLE;
                    end
                end

                ST_STORE: begin
                    if (lsu_done) begin
                        rsp_data_reg   <= {CPU_XLEN{1'b0}};
                        rsp_status_reg <= lsu_error ? 3'b001 : 3'b000;
                        rsp_pending    <= 1'b1;
                        state          <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
