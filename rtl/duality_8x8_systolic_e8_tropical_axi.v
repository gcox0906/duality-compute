// Track 165: Synthesizable 8x8 Pipelined Systolic Zero-Multiplier AI Accelerator RTL (Verilog-2001)
// Architecture: 64 parallel shift-add E8-coset + Tropical (min,+) Processing Elements with AXI-Stream Handshake.
// STRICT HARDWARE INVARIANT: ZERO hardware '*' multipliers, ZERO DSP48 blocks (100% LUT + shift-add + mux!).
// Target: $50 Lattice ECP5 / Xilinx Artix-7 FPGAs & Sky130 ASICs (`gcox0906/duality-compute`).

module duality_pe_zero_mult (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire               mode_tropical,
    input  wire signed [15:0] act_in,
    input  wire signed [3:0]  w_e8_q,
    input  wire signed [23:0] acc_in,
    output reg  signed [15:0] act_out,
    output reg  signed [23:0] acc_out
);
    wire        w_neg  = w_e8_q[3];
    wire [3:0]  w_abs  = w_neg ? (~w_e8_q + 4'd1) : w_e8_q;
    wire signed [23:0] act_ext = {{8{act_in[15]}}, act_in};

    wire signed [23:0] p0 = w_abs[0] ? act_ext            : 24'sd0;
    wire signed [23:0] p1 = w_abs[1] ? (act_ext <<< 1)    : 24'sd0;
    wire signed [23:0] p2 = w_abs[2] ? (act_ext <<< 2)    : 24'sd0;
    wire signed [23:0] p3 = w_abs[3] ? (act_ext <<< 3)    : 24'sd0;
    wire signed [23:0] prod_mag = p0 + p1 + p2 + p3;
    wire signed [23:0] prod_signed = w_neg ? (~prod_mag + 24'sd1) : prod_mag;

    wire signed [23:0] w_ext = {{20{w_e8_q[3]}}, w_e8_q};
    wire signed [23:0] trop_sum = act_ext + w_ext;
    wire signed [23:0] trop_min = (trop_sum < acc_in) ? trop_sum : acc_in;

    wire               w_is_zero = (w_e8_q == 4'sd0);
    wire signed [23:0] lin_next  = w_is_zero ? acc_in : (acc_in + prod_signed);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            act_out <= 16'sd0;
            acc_out <= 24'sd0;
        end else if (en) begin
            act_out <= act_in;
            acc_out <= mode_tropical ? trop_min : lin_next;
        end
    end
endmodule

module duality_8x8_systolic_e8_tropical_axi (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         mode_tropical,
    input  wire         s_axis_tvalid,
    output wire         s_axis_tready,
    input  wire [127:0] s_axis_tdata,
    input  wire         s_axis_tlast,
    input  wire [255:0] weights_8x8_flat,
    output reg          m_axis_tvalid,
    input  wire         m_axis_tready,
    output wire [191:0] m_axis_tdata,
    output reg          m_axis_tlast
);
    wire pipe_en = s_axis_tvalid & s_axis_tready;
    assign s_axis_tready = (~m_axis_tvalid) | m_axis_tready;

    wire signed [15:0] act_bus [0:7][0:8];
    wire signed [23:0] acc_bus [0:8][0:7];

    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : gen_row_in
            assign act_bus[r][0] = s_axis_tdata[(r*16) +: 16];
        end
        for (c = 0; c < 8; c = c + 1) begin : gen_col_init
            assign acc_bus[0][c] = mode_tropical ? 24'sd8388607 : 24'sd0;
            assign m_axis_tdata[(c*24) +: 24] = acc_bus[8][c];
        end
        for (r = 0; r < 8; r = r + 1) begin : gen_rows
            for (c = 0; c < 8; c = c + 1) begin : gen_cols
                localparam integer W_IDX = (r * 8 + c) * 4;
                duality_pe_zero_mult u_pe (
                    .clk           (clk),
                    .rst_n         (rst_n),
                    .en            (pipe_en),
                    .mode_tropical (mode_tropical),
                    .act_in        (act_bus[r][c]),
                    .w_e8_q        (weights_8x8_flat[W_IDX +: 4]),
                    .acc_in        (acc_bus[r][c]),
                    .act_out       (act_bus[r][c+1]),
                    .acc_out       (acc_bus[r+1][c])
                );
            end
        end
    endgenerate

    reg [7:0] valid_pipe;
    reg [7:0] last_pipe;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe    <= 8'd0;
            last_pipe     <= 8'd0;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
        end else if (s_axis_tready) begin
            valid_pipe    <= {valid_pipe[6:0], s_axis_tvalid};
            last_pipe     <= {last_pipe[6:0], s_axis_tlast & s_axis_tvalid};
            m_axis_tvalid <= valid_pipe[7];
            m_axis_tlast  <= last_pipe[7];
        end
    end
endmodule
