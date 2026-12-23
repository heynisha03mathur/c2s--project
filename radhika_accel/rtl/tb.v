`timescale 1ns/1ps
module tb;
    parameter P = 4; parameter N = 100;
    reg clk = 0, rst = 1, start = 0;
    wire done; wire [3:0] result;
    mlp_accel #(.P(P)) dut(.clk(clk), .rst(rst), .start(start), .done(done), .result(result));
    always #5 clk = ~clk;                       // 100 MHz
    reg signed [7:0] xall [0:N*64-1];
    reg [7:0] golden [0:N-1];
    integer img, j, errors = 0, cyc, total = 0;
    initial begin
        $readmemh("x.hex", xall); $readmemh("golden.hex", golden);
        repeat (3) @(posedge clk); #1 rst = 0;
        for (img = 0; img < N; img = img + 1) begin
            for (j = 0; j < 64; j = j + 1) dut.xmem[j] = xall[img*64+j];
            @(posedge clk); #1 start = 1; @(posedge clk); #1 start = 0; cyc = 1;
            while (!done) begin @(posedge clk); cyc = cyc + 1; end
            total = total + cyc;
            if (result !== golden[img][3:0]) errors = errors + 1;
        end
        $display("RESULT P=%0d images=%0d mismatches=%0d cycles_per_image=%0d", P, N, errors, total/N);
        $finish;
    end
    initial begin #50000000; $display("TIMEOUT"); $finish;
    end
endmodule
