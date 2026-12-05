using System.Runtime.InteropServices;

namespace ChronoMorph;

internal static class DisplayRefresh
{
    private const int CurrentSettings = -1;

    // Only the size and frequency fields of the Win32 DEVMODEW are needed here.
    [StructLayout(LayoutKind.Explicit, Size = 220)]
    private struct DevMode
    {
        [FieldOffset(68)] internal ushort Size;
        [FieldOffset(184)] internal uint Frequency;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumDisplaySettingsW(string deviceName, int mode, ref DevMode deviceMode);

    internal static uint? ForScreen(Screen screen)
    {
        var mode = new DevMode { Size = (ushort)Marshal.SizeOf<DevMode>() };
        return EnumDisplaySettingsW(screen.DeviceName, CurrentSettings, ref mode) && mode.Frequency > 1
            ? mode.Frequency : null;
    }
}
