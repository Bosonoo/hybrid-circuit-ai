// Testbench for bridge_top.v. Run with: python build.py sim (or run sim on Windows)
// First run 2026-11-26 hung: it sent its first frame during the bridge's
// power-on reset (128 clocks), so the frame was lost and the reply never came.
// It now waits out the reset, and gives up with FAIL after 80 ms simulated.
//
// Sends two step frames over the serial line, with a fake ADC that returns
// 1000 on channel 0 and 3000 on channel 1 (one frame late, with its channel ID
// in the top 4 bits), then checks the reply and the DAC's average output.
`timescale 1ns/1ps

module tb_bridge;
    reg clk = 1'b0;
    always #20 clk = ~clk;                  // 25 MHz

    reg  ser_in = 1'b1;                      // PC -> FPGA
    wire ser_out;                            // FPGA -> PC
    wire [3:0] dac_l, dac_r;
    wire csn, sclk, mosi;
    reg  miso = 1'b0;
    wire [7:0] led;

    bridge_top dut (
        .clk_25mhz(clk), .ftdi_txd(ser_in), .ftdi_rxd(ser_out),
        .audio_l(dac_l), .audio_r(dac_r),
        .adc_csn(csn), .adc_sclk(sclk), .adc_mosi(mosi), .adc_miso(miso),
        .led(led));

    // ---- fake MAX1112x in manual mode ----
    reg [15:0] cmd_in = 16'd0;
    reg [15:0] out_word = 16'd0;
    reg [3:0]  next_ch = 4'd0;
    reg [4:0]  bitn = 5'd0;
    function [11:0] value_of(input [3:0] ch);
        value_of = (ch == 4'd0) ? 12'd1000 : (ch == 4'd1) ? 12'd3000 : 12'd0;
    endfunction
    always @(negedge csn) begin
        out_word = {next_ch, value_of(next_ch)};
        bitn = 5'd0;
        miso = out_word[15];
    end
    always @(posedge sclk) if (!csn) cmd_in = {cmd_in[14:0], mosi};
    always @(negedge sclk) if (!csn) begin
        bitn = bitn + 5'd1;
        if (bitn < 16) miso = out_word[15 - bitn];
    end
    always @(posedge csn) next_ch = cmd_in[10:7];

    // ---- serial helpers (1 Mbaud) ----
    task send_byte(input [7:0] b);
        integer i;
        begin
            ser_in = 1'b0; #1000;
            for (i = 0; i < 8; i = i + 1) begin ser_in = b[i]; #1000; end
            ser_in = 1'b1; #1000;
        end
    endtask

    task send_frame(input [7:0] h, input [7:0] b1, input [7:0] b2, input [7:0] b3,
                    input [7:0] b4, input [7:0] b5, input [7:0] b6);
        begin
            send_byte(h); send_byte(b1); send_byte(b2); send_byte(b3);
            send_byte(b4); send_byte(b5); send_byte(b6);
            send_byte(b1 + b2 + b3 + b4 + b5 + b6);
        end
    endtask

    reg [7:0] rx_buf [0:7];
    integer   rx_n = 0;
    task recv_byte(output [7:0] b);
        integer i;
        begin
            @(negedge ser_out);
            #1500;
            for (i = 0; i < 8; i = i + 1) begin b[i] = ser_out; #1000; end
        end
    endtask

    // ---- DAC averaging ----
    real sum_l = 0.0, sum_r = 0.0;
    integer n_dac = 0;
    reg measuring = 1'b0;
    always @(posedge clk) if (measuring) begin
        sum_l = sum_l + dac_l; sum_r = sum_r + dac_r; n_dac = n_dac + 1;
    end

    integer errors = 0;
    reg [7:0] b;
    integer k;
    reg [15:0] mean_l, mean_r;
    // never hang: the whole test needs about 61 ms of simulated time
    initial begin
        #80000000;
        $display("FAIL timeout: the bridge stopped answering (errors so far: %0d)", errors);
        $finish;
    end

    initial begin
        #10000;                              // wait out the power-on reset (128 clocks = 5.12 us)
        // step 1: line 1 to 8.5 codes (0x8800), line 2 to 3.25 codes (0x3400)
        send_frame(8'hA5, 8'd1, 8'h88, 8'h00, 8'h34, 8'h00, 8'h00);
        for (k = 0; k < 8; k = k + 1) begin recv_byte(b); rx_buf[k] = b; end
        $display("reply 1 received at %0d ns", $time);
        #200000;                             // let the ADC average for 0.2 ms
        measuring = 1'b1;
        #200000;
        measuring = 1'b0;
        // step 2: same targets; the reply carries the averages since step 1
        send_frame(8'hA5, 8'd2, 8'h88, 8'h00, 8'h34, 8'h00, 8'h00);
        for (k = 0; k < 8; k = k + 1) begin recv_byte(b); rx_buf[k] = b; end
        mean_l = {rx_buf[2], rx_buf[3]};
        mean_r = {rx_buf[4], rx_buf[5]};
        $display("reply: %h %h  L=%0d R=%0d (x16)  status=%h", rx_buf[0], rx_buf[1], mean_l, mean_r, rx_buf[6]);
        if (rx_buf[0] != 8'h5A) begin $display("FAIL header"); errors = errors + 1; end
        if (rx_buf[1] != 8'd2) begin $display("FAIL sequence"); errors = errors + 1; end
        if (rx_buf[7] != rx_buf[1] + rx_buf[2] + rx_buf[3] + rx_buf[4] + rx_buf[5] + rx_buf[6]) begin
            $display("FAIL checksum"); errors = errors + 1; end
        if (mean_l < 16'd15900 || mean_l > 16'd16100) begin $display("FAIL ADC line 1 mean"); errors = errors + 1; end
        if (mean_r < 16'd47900 || mean_r > 16'd48100) begin $display("FAIL ADC line 2 mean"); errors = errors + 1; end
        $display("DAC averages: line 1 %f (want 8.5), line 2 %f (want 3.25)", sum_l / n_dac, sum_r / n_dac);
        if (sum_l / n_dac < 8.45 || sum_l / n_dac > 8.55) begin $display("FAIL DAC line 1"); errors = errors + 1; end
        if (sum_r / n_dac < 3.20 || sum_r / n_dac > 3.30) begin $display("FAIL DAC line 2"); errors = errors + 1; end
        // watchdog: after 60 ms of silence the lines must be at 0
        #60000000;
        if (dac_l != 4'd0 || dac_r != 4'd0) begin $display("FAIL watchdog"); errors = errors + 1; end
        if (errors == 0) $display("PASS"); else $display("FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
