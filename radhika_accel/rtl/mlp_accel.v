// Small int8 MAC-array accelerator for a 64-32-10 MLP.
// P = number of MAC units working in parallel (each MAC computes one output neuron).
// One input value is broadcast to all MACs each cycle; every MAC reads its own weight.
module mlp_accel #(parameter P = 4, parameter SHIFT1 = 10) (
    input  clk, input rst, input start,
    output reg done, output reg [3:0] result
);
    localparam N_IN = 64, N_HID = 32, N_OUT = 10;
    reg signed [7:0]  xmem [0:N_IN-1];       // input image (filled by testbench)
    reg signed [7:0]  w1   [0:N_HID*N_IN-1];
    reg signed [7:0]  w2   [0:N_OUT*N_HID-1];
    reg signed [31:0] b1   [0:N_HID-1];
    reg signed [31:0] b2   [0:N_OUT-1];
    reg signed [7:0]  hmem [0:N_HID-1];      // hidden activations (int8, after ReLU+shift)
    reg signed [31:0] logit[0:N_OUT-1];
    initial begin
        $readmemh("w1.hex", w1); $readmemh("w2.hex", w2);
        $readmemh("b1.hex", b1); $readmemh("b2.hex", b2);
    end

    reg signed [31:0] acc [0:P-1];           // one accumulator per MAC
    localparam S_IDLE=0, S_L1=1, S_L1W=2, S_L2=3, S_L2W=4, S_ARG=5;
    reg [2:0] state;
    reg [7:0] g;                              // group index (which P neurons)
    reg [7:0] i;                              // input index
    reg [7:0] k;                              // argmax index
    reg signed [31:0] best;
    integer p, n;
    reg signed [31:0] t;

    always @(posedge clk) begin
        done <= 0;
        if (rst) state <= S_IDLE;
        else case (state)
        S_IDLE: if (start) begin
            g <= 0; i <= 0; state <= S_L1;
            for (p=0;p<P;p=p+1) acc[p] <= 0;
        end
        S_L1: begin   // P multiply-accumulates per cycle
            for (p=0;p<P;p=p+1) begin
                n = g*P+p;
                if (n < N_HID) acc[p] <= acc[p] + xmem[i] * w1[n*N_IN+i];
            end
            if (i == N_IN-1) state <= S_L1W; else i <= i + 1;
        end
        S_L1W: begin  // add bias, ReLU, shift, clamp to int8; store
            for (p=0;p<P;p=p+1) begin
                n = g*P+p;
                if (n < N_HID) begin
                    t = acc[p] + b1[n]; if (t < 0) t = 0; t = t >>> SHIFT1; if (t > 127) t = 127;
                    hmem[n] <= t[7:0];
                end
                acc[p] <= 0;
            end
            i <= 0;
            if ((g+1)*P >= N_HID) begin g <= 0; state <= S_L2; end
            else begin g <= g + 1; state <= S_L1; end
        end
        S_L2: begin
            for (p=0;p<P;p=p+1) begin
                n = g*P+p;
                if (n < N_OUT) acc[p] <= acc[p] + hmem[i] * w2[n*N_HID+i];
            end
            if (i == N_HID-1) state <= S_L2W; else i <= i + 1;
        end
        S_L2W: begin
            for (p=0;p<P;p=p+1) begin
                n = g*P+p;
                if (n < N_OUT) logit[n] <= acc[p] + b2[n];
                acc[p] <= 0;
            end
            i <= 0;
            if ((g+1)*P >= N_OUT) begin k <= 0; best <= -32'sh7fffffff; result <= 0; state <= S_ARG; end
            else begin g <= g + 1; state <= S_L2; end
        end
        S_ARG: begin  // pick the biggest logit, one per cycle
            if (logit[k] > best) begin best <= logit[k]; result <= k[3:0]; end
            if (k == N_OUT-1) begin done <= 1; state <= S_IDLE; end else k <= k + 1;
        end
        endcase
    end
endmodule
