`timescale 1ns / 1ps

// nn_start is a sample-valid strobe. Submit 147 samples, then wait for
// predict_Ready before starting the next window. Sample gaps are allowed.
module snn_classifier (
    input wire rst,
    input wire clk,
    input wire nn_start,
    input wire [95:0] nn_data,
    output reg predict_Ready,
    output reg [2:0] predictions
);
    localparam [7:0] LAST_SAMPLE = 8'd146;
    localparam [2:0] CAPTURE = 3'd0, START_CORE = 3'd1, READ_SAMPLE = 3'd2,
                     SEND_SAMPLE = 3'd3, WAIT_RESULT = 3'd4;

    reg [2:0] state;
    reg [7:0] index;
    (* ram_style = "block" *) reg [95:0] window_samples [0:146];
    reg [95:0] sample_word;
    wire sample_ready;
    wire [167:0] result_word;
    wire result_valid;

    SNN core (
        .ap_clk(clk),
        .ap_rst_n(!rst),
        .ap_start(state == START_CORE && !rst),
        .ap_done(),
        .ap_idle(),
        .ap_ready(),
        .samples_TDATA(sample_word),
        .samples_TVALID(state == SEND_SAMPLE && !rst),
        .samples_TREADY(sample_ready),
        .results_TDATA(result_word),
        .results_TVALID(result_valid),
        .results_TREADY(state == WAIT_RESULT && !rst)
    );

    // Keep storage and the synchronous read register off reset for BRAM inference.
    always @(posedge clk) begin
        if (!rst && state == CAPTURE && nn_start) begin
            window_samples[index] <= nn_data;
        end
        if (!rst && state == READ_SAMPLE) begin
            sample_word <= window_samples[index];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= CAPTURE;
            index <= 8'd0;
            predict_Ready <= 1'b0;
            predictions <= 3'd0;
        end else begin
            predict_Ready <= 1'b0;
            case (state)
                CAPTURE: if (nn_start) begin
                    if (index == LAST_SAMPLE) begin
                        index <= 8'd0;
                        state <= START_CORE;
                    end else begin
                        index <= index + 8'd1;
                    end
                end
                START_CORE: state <= READ_SAMPLE;
                READ_SAMPLE: state <= SEND_SAMPLE;
                SEND_SAMPLE: if (sample_ready) begin
                    if (index == LAST_SAMPLE) begin
                        state <= WAIT_RESULT;
                    end else begin
                        index <= index + 8'd1;
                        state <= READ_SAMPLE;
                    end
                end
                WAIT_RESULT: if (result_valid) begin
                    // Raw SNN output is zero-based. The public class is 1..5.
                    predictions <= result_word[162:160] + 3'd1;
                    predict_Ready <= 1'b1;
                    index <= 8'd0;
                    state <= CAPTURE;
                end
                default: begin
                    index <= 8'd0;
                    state <= CAPTURE;
                end
            endcase
        end
    end
endmodule
