// ULX3S bridge for the hybrid virtual-physical network (milestone M4).
//
// Simulated (tb_bridge.v PASS), built and run on the ULX3S 85F on 2026-11-26:
// it answers every frame and its watchdog works. Its ADC path is not yet checked
// on the board. Build with `python build.py sim|build|prog` (or run.bat on
// Windows) and OSS CAD Suite. The pins in ulx3s_bridge.lpf were checked against
// the official ulx3s_v20.lpf.
//
// Every step:
//   PC -> board  8 bytes: A5 seq tgtL_hi tgtL_lo tgtR_hi tgtR_lo flags sum
//   board -> PC  8 bytes: 5A seq adcL_hi adcL_lo adcR_hi adcR_lo status sum
// tgtL / tgtR: each line's DAC target, 4.12 fixed point (0..15.999 DAC codes).
// adcL / adcR: mean ADC reading of each line since the previous step frame,
//              12.4 fixed point (12-bit ADC code with 4 fractional bits).
// sum: the six bytes after the first, added mod 256.
//
// Config frame (sets things the PC can fix without a rebuild):
//   C3 cap chL chR cmd_hi cmd_lo opts sum
//   cap: highest DAC code allowed (default 12 of 15, about 2.6 V)
//   chL, chR: ADC channel wired to each line
//   cmd: 16-bit ADC command word; bits 10..7 are replaced by the channel
//   opts bit 0: route ADC results by the channel ID in their top 4 bits (default 1)
//
// Safety: the DAC code never exceeds `cap`; if no valid step frame arrives
// for 50 ms, both lines drop to 0 V.

module bridge_top (
    input  wire       clk_25mhz,
    input  wire       ftdi_txd,      // PC -> FPGA serial
    output wire       ftdi_rxd,      // FPGA -> PC serial
    output wire [3:0] audio_l,       // line 1 (jack tip)
    output wire [3:0] audio_r,       // line 2 (jack ring 1)
    output wire       adc_csn,
    output wire       adc_sclk,
    output wire       adc_mosi,
    input  wire       adc_miso,
    output wire [7:0] led
);
    localparam CLK_HZ = 25_000_000;
    localparam BAUD   = 1_000_000;
    wire clk = clk_25mhz;

    // power-on reset
    reg [7:0] por = 8'd0;
    wire rst = ~por[7];
    always @(posedge clk) if (~por[7]) por <= por + 8'd1;

    // ---------------- UART ----------------
    wire [7:0] rx_byte;
    wire       rx_valid;
    uart_rx #(.CLKS_PER_BIT(CLK_HZ / BAUD)) u_rx (
        .clk(clk), .rst(rst), .rx(ftdi_txd), .data(rx_byte), .valid(rx_valid));

    reg  [7:0] tx_byte = 8'd0;
    reg        tx_start = 1'b0;
    wire       tx_busy;
    uart_tx #(.CLKS_PER_BIT(CLK_HZ / BAUD)) u_tx (
        .clk(clk), .rst(rst), .data(tx_byte), .start(tx_start), .tx(ftdi_rxd), .busy(tx_busy));

    // ---------------- settings ----------------
    reg [3:0]  cap     = 4'd12;
    reg [3:0]  ch_l    = 4'd0;
    reg [3:0]  ch_r    = 4'd1;
    reg [15:0] adc_cmd = 16'h0804;   // manual scan, channel ID on: CHECK against the MAX1112x datasheet
    reg        use_id  = 1'b1;

    // ---------------- frame receiver ----------------
    reg [7:0]  fb1, fb2, fb3, fb4, fb5, fb6;
    reg [7:0]  head = 8'd0;
    reg [2:0]  fidx = 3'd0;
    reg [7:0]  fsum = 8'd0;
    reg        frame_ok = 1'b0;      // one-cycle pulse: a valid step frame arrived
    reg [15:0] tgt_l = 16'd0, tgt_r = 16'd0;
    reg [7:0]  seq = 8'd0;
    reg [7:0]  bad_frames = 8'd0;

    always @(posedge clk) begin
        frame_ok <= 1'b0;
        if (rst) begin
            fidx <= 3'd0;
        end else if (rx_valid) begin
            case (fidx)
                3'd0: if (rx_byte == 8'hA5 || rx_byte == 8'hC3) begin
                          head <= rx_byte; fsum <= 8'd0; fidx <= 3'd1;
                      end
                3'd1: begin fb1 <= rx_byte; fsum <= fsum + rx_byte; fidx <= 3'd2; end
                3'd2: begin fb2 <= rx_byte; fsum <= fsum + rx_byte; fidx <= 3'd3; end
                3'd3: begin fb3 <= rx_byte; fsum <= fsum + rx_byte; fidx <= 3'd4; end
                3'd4: begin fb4 <= rx_byte; fsum <= fsum + rx_byte; fidx <= 3'd5; end
                3'd5: begin fb5 <= rx_byte; fsum <= fsum + rx_byte; fidx <= 3'd6; end
                3'd6: begin fb6 <= rx_byte; fsum <= fsum + rx_byte; fidx <= 3'd7; end
                3'd7: begin
                          fidx <= 3'd0;
                          if (rx_byte != fsum) begin
                              bad_frames <= bad_frames + 8'd1;
                          end else if (head == 8'hA5) begin
                              seq <= fb1;
                              tgt_l <= {fb2, fb3};
                              tgt_r <= {fb4, fb5};
                              frame_ok <= 1'b1;
                          end else begin
                              cap <= fb1[3:0];
                              ch_l <= fb2[3:0];
                              ch_r <= fb3[3:0];
                              adc_cmd <= {fb4, fb5};
                              use_id <= fb6[0];
                          end
                      end
            endcase
        end
    end

    // ---------------- watchdog ----------------
    localparam [21:0] WD_TICKS = CLK_HZ / 20;   // 50 ms
    reg [21:0] wd = 22'd0;
    reg        wd_tripped = 1'b1;
    always @(posedge clk) begin
        if (frame_ok) begin
            wd <= 22'd0;
            wd_tripped <= 1'b0;
        end else if (wd != WD_TICKS) begin
            wd <= wd + 22'd1;
        end else begin
            wd_tripped <= 1'b1;
        end
    end
    wire [15:0] live_l = wd_tripped ? 16'd0 : tgt_l;
    wire [15:0] live_r = wd_tripped ? 16'd0 : tgt_r;

    // ---------------- level fillers ----------------
    level_filler u_fill_l (.clk(clk), .rst(rst), .target(live_l), .cap(cap), .code(audio_l));
    level_filler u_fill_r (.clk(clk), .rst(rst), .target(live_r), .cap(cap), .code(audio_r));

    // ---------------- ADC sampling and per-line averaging ----------------
    wire [15:0] adc_word;
    wire        adc_done;
    reg         adc_go = 1'b0;
    reg         req_r = 1'b0;        // channel requested in the frame now running (0 = line 1)
    reg         prev_r = 1'b0;       // channel whose conversion this frame returns
    wire [15:0] cmd_l = {adc_cmd[15:11], ch_l, adc_cmd[6:0]};
    wire [15:0] cmd_r = {adc_cmd[15:11], ch_r, adc_cmd[6:0]};
    spi16 #(.HALF_PERIOD(2)) u_spi (
        .clk(clk), .rst(rst), .go(adc_go), .cmd(req_r ? cmd_r : cmd_l),
        .result(adc_word), .done(adc_done),
        .csn(adc_csn), .sclk(adc_sclk), .mosi(adc_mosi), .miso(adc_miso));

    wire [3:0] got_ch = adc_word[15:12];
    wire to_r = use_id ? (got_ch == ch_r) : prev_r;
    wire to_l = use_id ? (got_ch == ch_l) : ~prev_r;
    wire [27:0] sample = {16'd0, adc_word[11:0]};

    reg [27:0] acc_l = 28'd0, acc_r = 28'd0;
    reg [15:0] n_l = 16'd0, n_r = 16'd0;
    reg [27:0] snap_acc_l = 28'd0, snap_acc_r = 28'd0;
    reg [15:0] snap_n_l = 16'd1, snap_n_r = 16'd1;
    reg        snap_ready = 1'b0;
    reg        started = 1'b0;

    always @(posedge clk) begin
        adc_go <= 1'b0;
        snap_ready <= 1'b0;
        if (rst) begin
            started <= 1'b0;
        end else begin
            if (!started) begin
                adc_go <= 1'b1;
                started <= 1'b1;
            end
            if (frame_ok) begin
                // close the window: hand the sums to the reply, start new ones
                snap_acc_l <= acc_l; snap_n_l <= (n_l == 16'd0) ? 16'd1 : n_l;
                snap_acc_r <= acc_r; snap_n_r <= (n_r == 16'd0) ? 16'd1 : n_r;
                snap_ready <= 1'b1;
                acc_l <= (adc_done && to_l) ? sample : 28'd0;
                n_l   <= (adc_done && to_l) ? 16'd1  : 16'd0;
                acc_r <= (adc_done && to_r) ? sample : 28'd0;
                n_r   <= (adc_done && to_r) ? 16'd1  : 16'd0;
            end else if (adc_done) begin
                if (to_l) begin acc_l <= acc_l + sample; n_l <= n_l + 16'd1; end
                if (to_r) begin acc_r <= acc_r + sample; n_r <= n_r + 16'd1; end
            end
            if (adc_done) begin
                prev_r <= req_r;
                req_r <= ~req_r;
                adc_go <= 1'b1;
            end
        end
    end

    // ---------------- reply ----------------
    wire [15:0] mean_l, mean_r;
    wire        dl_done, dr_done;
    udiv32 u_div_l (.clk(clk), .go(snap_ready), .num({snap_acc_l, 4'd0}), .den(snap_n_l), .q(mean_l), .done(dl_done));
    udiv32 u_div_r (.clk(clk), .go(snap_ready), .num({snap_acc_r, 4'd0}), .den(snap_n_r), .q(mean_r), .done(dr_done));

    reg [3:0] rstate = 4'd0;
    reg [7:0] ob0, ob1, ob2, ob3, ob4, ob5, ob6, ob7;
    reg [2:0] oidx = 3'd0;
    reg       got_l = 1'b0, got_r = 1'b0;

    always @(posedge clk) begin
        tx_start <= 1'b0;
        if (rst) begin
            rstate <= 4'd0;
        end else case (rstate)
            4'd0: if (snap_ready) begin got_l <= 1'b0; got_r <= 1'b0; rstate <= 4'd1; end
            4'd1: begin
                      if (dl_done) got_l <= 1'b1;
                      if (dr_done) got_r <= 1'b1;
                      if ((got_l || dl_done) && (got_r || dr_done)) rstate <= 4'd2;
                  end
            4'd2: begin
                      ob0 <= 8'h5A; ob1 <= seq;
                      ob2 <= mean_l[15:8]; ob3 <= mean_l[7:0];
                      ob4 <= mean_r[15:8]; ob5 <= mean_r[7:0];
                      ob6 <= {wd_tripped, use_id, 2'd0, cap};
                      rstate <= 4'd3;
                  end
            4'd3: begin
                      ob7 <= ob1 + ob2 + ob3 + ob4 + ob5 + ob6;
                      oidx <= 3'd0;
                      rstate <= 4'd4;
                  end
            4'd4: if (!tx_busy) begin
                      case (oidx)
                          3'd0: tx_byte <= ob0; 3'd1: tx_byte <= ob1;
                          3'd2: tx_byte <= ob2; 3'd3: tx_byte <= ob3;
                          3'd4: tx_byte <= ob4; 3'd5: tx_byte <= ob5;
                          3'd6: tx_byte <= ob6; default: tx_byte <= ob7;
                      endcase
                      tx_start <= 1'b1;
                      rstate <= 4'd5;
                  end
            4'd5: if (tx_busy) rstate <= 4'd6;             // the byte has started
            4'd6: if (!tx_busy) begin
                      if (oidx == 3'd7) rstate <= 4'd0;
                      else begin oidx <= oidx + 3'd1; rstate <= 4'd4; end
                  end
            default: rstate <= 4'd0;
        endcase
    end

    // ---------------- LEDs ----------------
    reg [23:0] beat = 24'd0;
    always @(posedge clk) beat <= beat + 24'd1;
    reg rx_toggle = 1'b0;
    always @(posedge clk) if (frame_ok) rx_toggle <= ~rx_toggle;
    // LED 0 heartbeat, 1 lines off (watchdog), 2 frames arriving, 3 bad frame seen, 4-7 line 1's DAC code
    assign led = {audio_l, bad_frames != 8'd0, rx_toggle, wd_tripped, beat[23]};
endmodule
