// Integration revision 0x52. 100 MHz clock. Not a certified safety controller.
// AR0 and AR10..13: normally-closed healthy-high inputs, external pull-downs.
// Servo power-stop remains an independent physical circuit.
module robot_io #(
    parameter integer WATCHDOG_CYCLES = 100000000
) (
    input wire clk,
    input wire resetn,
    input wire [31:0] cpu_o,
    input wire [31:0] cpu_t,
    output wire [31:0] cpu_i,
    input wire uart_tx,
    output wire uart_rx,
    inout wire [19:0] arduino_gpio_tri_io
);
    wire [19:0] pins;
    wire [19:0] drive;
    wire [19:0] tristate;
    (* ASYNC_REG = "TRUE" *) reg [4:0] safe_meta = 0, safe_sync = 0;
    reg [31:0] watchdog = 0;
    reg last_heartbeat = 0;
    reg fault = 0;
    wire armed = cpu_o[21] && !cpu_t[21];
    wire heartbeat = cpu_o[20];
    wire healthy = &safe_sync;
    wire permit = armed && healthy && !fault && (watchdog != 0);

    always @(posedge clk) begin
        if (!resetn) begin
            safe_meta <= 0;
            safe_sync <= 0;
            watchdog <= 0;
            last_heartbeat <= 0;
            fault <= 0;
        end else begin
            safe_meta <= {pins[13:10], pins[0]};
            safe_sync <= safe_meta;
            last_heartbeat <= heartbeat;
            if (!armed) begin
                watchdog <= 0;
                fault <= 0;
            end else if (!healthy) begin
                watchdog <= 0;
                fault <= 1;
            end else if (!fault && heartbeat != last_heartbeat) begin
                watchdog <= WATCHDOG_CYCLES;
            end else if (watchdog != 0) begin
                watchdog <= watchdog - 1;
            end else begin
                fault <= 1;
            end
        end
    end

    // Fixed allocation: the old Arduino MicroBlaze no longer owns this header.
    genvar i;
    generate for (i=0; i<20; i=i+1) begin: pin
        if (i == 2 || i == 4) begin: pulse
            assign drive[i] = cpu_o[i] && permit;
            assign tristate[i] = 1'b0;
        end else if (i == 3 || i == 5) begin: direction
            assign drive[i] = cpu_o[i];
            assign tristate[i] = 1'b0;
        end else if (i == 6) begin: tx
            assign drive[i] = uart_tx;
            assign tristate[i] = 1'b0;
        end else if (i == 8 || i == 9) begin: open_drain
            assign drive[i] = 1'b0; // never actively drive I2C high
            assign tristate[i] = cpu_t[i];
        end else begin: input_only
            assign drive[i] = 1'b0;
            assign tristate[i] = 1'b1;
        end
        IOBUF pad(.I(drive[i]), .O(pins[i]), .T(tristate[i]),
                  .IO(arduino_gpio_tri_io[i]));
    end endgenerate
    assign uart_rx = pins[7];
    assign cpu_i = {8'h52, fault, permit, 2'b0, pins};
endmodule
