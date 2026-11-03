`timescale 1ns/1ps
module tb_robot_io;
    reg clk=0;
    always #5 clk=~clk;
    reg resetn=0;
    reg [31:0] cpu_o=0;
    reg [31:0] cpu_t=32'hffcfffff;
    wire [31:0] cpu_i;
    tri [19:0] header;
    reg [4:0] healthy=5'b11111;
    assign header[0]=healthy[0];
    assign header[10]=healthy[1];
    assign header[11]=healthy[2];
    assign header[12]=healthy[3];
    assign header[13]=healthy[4];
    pullup(header[8]); pullup(header[9]);
    wire uart_rx;
    robot_io #(.WATCHDOG_CYCLES(10)) dut(clk,resetn,cpu_o,cpu_t,cpu_i,1'b1,uart_rx,header);
    task cycles(input integer n); repeat(n) @(negedge clk); endtask
    task check(input condition, input [511:0] message);
        if (!condition) begin $display("FAIL %s",message); $fatal(1); end
    endtask
    initial begin
        cpu_o[2]=1; cpu_o[4]=1;
        cycles(2); resetn=1; cycles(4);
        check(header[2]===0 && header[4]===0,"reset/unarmed pulses suppressed");
        check(cpu_i[31:24]===8'h52,"revision signature");
        check(header[8]===1,"SDA released");
        cpu_t[8]=0; cycles(1); check(header[8]===0,"SDA open drain low");
        cpu_t[8]=1; cycles(1); check(header[8]===1,"SDA release again");
        cpu_o[20]=1; cpu_o[21]=1; cycles(2);
        check(cpu_i[22]===1 && header[2]===1,"fresh heartbeat permits pulses");
        cycles(12);
        check(header[2]===0 && cpu_i[23]===1,"watchdog expiry latches fault");
        cpu_o[20]=0; cycles(2);
        check(header[2]===0,"late heartbeat cannot clear fault");
        cpu_o[21]=0; cycles(2);
        cpu_o[20]=1; cpu_o[21]=1; cycles(2);
        check(header[2]===1,"explicit disarm and rearm");
        healthy[2]=0; cycles(4);
        check(header[2]===0 && header[4]===0,"limit stops both pulse channels");
        healthy[2]=1; cpu_o[20]=0; cycles(4);
        check(header[2]===0,"limit recovery cannot spontaneously restart");
        cpu_o[21]=0; cycles(2); cpu_o[20]=1; cpu_o[21]=1; cycles(2);
        healthy[0]=0; cycles(4);
        check(header[2]===0 && cpu_i[23]===1,"emergency stop input");
        $display("ROBOT_IO_TEST_PASS"); $finish;
    end
endmodule
