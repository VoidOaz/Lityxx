// Compile with .NET SDK and place math_engine.dll (or libmath_engine.so) beside the executable.
using System;
using System.Runtime.InteropServices;

internal static class LityxNative
{
    private const string Lib = "math_engine";

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int lx_c_init();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern void lx_c_shutdown();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr lx_c_version_str();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern long fast_add(long a, long b);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern double compute_series(long n, double scale);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern byte is_prime(long n);
}

internal static class Program
{
    private static void Main()
    {
        LityxNative.lx_c_init();
        string ver = Marshal.PtrToStringUTF8(LityxNative.lx_c_version_str()) ?? "";
        Console.WriteLine($"Lityx {ver}");
        Console.WriteLine($"fast_add(12, 30) = {LityxNative.fast_add(12, 30)}");
        Console.WriteLine($"compute_series(10000, 2.0) = {LityxNative.compute_series(10000, 2.0)}");
        Console.WriteLine($"is_prime(97) = {LityxNative.is_prime(97) != 0}");
        LityxNative.lx_c_shutdown();
    }
}
