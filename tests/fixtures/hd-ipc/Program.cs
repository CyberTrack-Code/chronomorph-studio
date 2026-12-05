using System.Text;

if (args.Contains("--probe"))
{
    Console.WriteLine("""{"ordinal":0,"identity":{"pci":[0,3,0]}}""");
    return 0;
}
if (args.Contains("--meter"))
{
    Console.ReadLine();
    Console.WriteLine("""["luid_0x00000000_0x00000001_phys_0",3500,14000]""");
    Console.In.ReadToEnd();
    return 0;
}
if (args.Contains("--hd-render"))
{
    using Stream input = Console.OpenStandardInput();
    // Read exactly the preflight line, then the synthetic image after readiness.
    int next;
    do { next = input.ReadByte(); } while (next >= 0 && next != '\n');
    Console.Error.WriteLine("trace native_gpu_ready");
    byte[] frame = new byte[9];
    input.ReadExactly(frame);
    string mode = File.ReadAllText("case.txt");
    File.WriteAllText("worker.pid", $"{mode} {Environment.ProcessId}");
    using Stream output = Console.OpenStandardOutput();
    output.WriteByte(mode == "invalid-discriminator" ? (byte)255 : (byte)2);
    output.Write(Encoding.ASCII.GetBytes(mode == "truncated" ? "ABCDEFGH" : "ABCDEFGHI"));
    if (mode == "overlong") output.WriteByte(0);
    Console.Error.WriteLine("""trace torch_final={"torchFinalAllocatedBytes":0,"torchFinalReservedBytes":0}""");
    if (mode != "missing-audit")
        Console.Error.WriteLine(mode == "dirty-audit"
            ? """trace torch_exit={"torchFinalAllocatedBytes":128,"torchFinalReservedBytes":128}"""
            : """trace torch_exit={"torchFinalAllocatedBytes":0,"torchFinalReservedBytes":0}""");
    Console.Error.WriteLine("trace restricted_socket_attempts=0");
    Console.Error.WriteLine("trace restricted_process_exit=0x00000000 peak_committed_bytes=4096");
    if (mode != "unjoined") Console.Error.WriteLine("trace restricted_job_released");
    return 0;
}
return 2;
