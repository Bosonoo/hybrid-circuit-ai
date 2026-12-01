// Small building blocks for bridge_top.v. Simulated and built with it on 2026-11-26.

// 8N1 UART receiver; samples each bit in its middle.
module uart_rx #(parameter CLKS_PER_BIT = 25) (
    input  wire       clk,
    input  wire       rst,
    input  wire       rx,
    output reg  [7:0] data = 8'd0,
    output reg        valid = 1'b0
);
    reg r1 = 1'b1, r2 = 1'b1;
    always @(posedge clk) begin r1 <= rx; r2 <= r1; end
    localparam IDLE = 2'd0, START = 2'd1, BITS = 2'd2, STOP = 2'd3;
    reg [1:0]  st = IDLE;
    reg [15:0] cnt = 16'd0;
    reg [2:0]  nbit = 3'd0;
    reg [7:0]  sh = 8'd0;
    always @(posedge clk) begin
        valid <= 1'b0;
        if (rst) st <= IDLE;
        else case (st)
            IDLE:  if (!r2) begin st <= START; cnt <= CLKS_PER_BIT / 2; end
            START: if (cnt == 0) begin
                       if (!r2) begin st <= BITS; cnt <= CLKS_PER_BIT - 1; nbit <= 3'd0; end
                       else st <= IDLE;
                   end else cnt <= cnt - 16'd1;
            BITS:  if (cnt == 0) begin
                       sh <= {r2, sh[7:1]};
                       cnt <= CLKS_PER_BIT - 1;
                       if (nbit == 3'd7) st <= STOP; else nbit <= nbit + 3'd1;
                   end else cnt <= cnt - 16'd1;
            STOP:  if (cnt == 0) begin
                       if (r2) begin data <= sh; valid <= 1'b1; end
                       st <= IDLE;
                   end else cnt <= cnt - 16'd1;
        endcase
    end
endmodule

// 8N1 UART transmitter.
module uart_tx #(parameter CLKS_PER_BIT = 25) (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] data,
    input  wire       start,
    output reg        tx = 1'b1,
    output reg        busy = 1'b0
);
    reg [9:0]  sh = 10'h3FF;
    reg [3:0]  n = 4'd0;
    reg [15:0] cnt = 16'd0;
    always @(posedge clk) begin
        if (rst) begin
            tx <= 1'b1; busy <= 1'b0;
        end else if (!busy) begin
            if (start) begin
                sh <= {1'b1, data, 1'b0};
                busy <= 1'b1; n <= 4'd0; cnt <= CLKS_PER_BIT - 1; tx <= 1'b0;
            end
        end else if (cnt == 0) begin
            if (n == 4'd9) begin busy <= 1'b0; tx <= 1'b1; end
            else begin n <= n + 4'd1; tx <= sh[n + 4'd1]; cnt <= CLKS_PER_BIT - 1; end
        end else cnt <= cnt - 16'd1;
    end
endmodule

// 16-bit SPI master, mode 0 (clock idles low, sample on the rising edge).
// One frame per `go`: shifts `cmd` out MSB first and `result` in.
module spi16 #(parameter HALF_PERIOD = 2) (
    input  wire        clk,
    input  wire        rst,
    input  wire        go,
    input  wire [15:0] cmd,
    output reg  [15:0] result = 16'd0,
    output reg         done = 1'b0,
    output reg         csn = 1'b1,
    output reg         sclk = 1'b0,
    output reg         mosi = 1'b0,
    input  wire        miso
);
    reg [15:0] tx = 16'd0, rxs = 16'd0;
    reg [4:0]  nb = 5'd0;
    reg [7:0]  cnt = 8'd0;
    reg [1:0]  st = 2'd0;
    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            st <= 2'd0; csn <= 1'b1; sclk <= 1'b0;
        end else case (st)
            2'd0: if (go) begin
                      tx <= cmd; mosi <= cmd[15]; csn <= 1'b0;
                      cnt <= HALF_PERIOD; st <= 2'd1;
                  end
            2'd1: if (cnt == 0) begin st <= 2'd2; nb <= 5'd0; cnt <= HALF_PERIOD - 1; end
                  else cnt <= cnt - 8'd1;
            2'd2: if (cnt == 0) begin
                      cnt <= HALF_PERIOD - 1;
                      if (!sclk) begin
                          sclk <= 1'b1;
                          rxs <= {rxs[14:0], miso};
                      end else begin
                          sclk <= 1'b0;
                          nb <= nb + 5'd1;
                          if (nb == 5'd15) begin st <= 2'd3; cnt <= 2 * HALF_PERIOD; end
                          else begin tx <= {tx[14:0], 1'b0}; mosi <= tx[14]; end
                      end
                  end else cnt <= cnt - 8'd1;
            2'd3: if (cnt == 0) begin csn <= 1'b1; result <= rxs; done <= 1'b1; st <= 2'd0; end
                  else cnt <= cnt - 8'd1;
        endcase
    end
endmodule

// Level filler: makes the average output code equal a 4.12 fixed-point target
// by switching between the two nearest codes (first-order sigma-delta at clk/8).
module level_filler (
    input  wire        clk,
    input  wire        rst,
    input  wire [15:0] target,
    input  wire [3:0]  cap,
    output reg  [3:0]  code = 4'd0
);
    reg [2:0]  div = 3'd0;
    reg [11:0] acc = 12'd0;
    wire [12:0] sum = {1'b0, acc} + {1'b0, target[11:0]};
    wire [4:0]  want = {1'b0, target[15:12]} + {4'd0, sum[12]};
    wire [4:0]  capped = (want > {1'b0, cap}) ? {1'b0, cap} : want;
    always @(posedge clk) begin
        if (rst) begin
            code <= 4'd0; acc <= 12'd0; div <= 3'd0;
        end else begin
            div <= div + 3'd1;
            if (div == 3'd0) begin
                acc <= sum[11:0];
                code <= capped[3:0];
            end
        end
    end
endmodule

// Unsigned 32 / 16 division, one quotient bit per clock; quotient saturates at 16 bits.
module udiv32 (
    input  wire        clk,
    input  wire        go,
    input  wire [31:0] num,
    input  wire [15:0] den,
    output reg  [15:0] q = 16'd0,
    output reg         done = 1'b0
);
    reg [31:0] N = 32'd0, Q = 32'd0;
    reg [16:0] R = 17'd0;
    reg [15:0] D = 16'd1;
    reg [5:0]  k = 6'd0;
    reg        busy = 1'b0;
    wire [16:0] rn = {R[15:0], N[31]};
    always @(posedge clk) begin
        done <= 1'b0;
        if (go) begin
            N <= num; D <= (den == 16'd0) ? 16'd1 : den; R <= 17'd0; Q <= 32'd0; k <= 6'd32; busy <= 1'b1;
        end else if (busy) begin
            if (k == 6'd0) begin
                busy <= 1'b0; done <= 1'b1;
                q <= (Q[31:16] != 16'd0) ? 16'hFFFF : Q[15:0];
            end else begin
                if (rn >= {1'b0, D}) begin R <= rn - {1'b0, D}; Q <= {Q[30:0], 1'b1}; end
                else begin R <= rn; Q <= {Q[30:0], 1'b0}; end
                N <= {N[30:0], 1'b0};
                k <= k - 6'd1;
            end
        end
    end
endmodule
