using System;

// .NET startup hook entry point: must be a type named "StartupHook" in the global namespace
// with "public static void Initialize()". It runs on the main thread before Main, so it does
// NOT touch WPF here; LS2LSFG4.UiHook.Entry waits for the app's own Application object.
internal static class StartupHook
{
    public static void Initialize()
    {
        try
        {
            LS2LSFG4.UiHook.Entry.Start();
        }
        catch (Exception ex)
        {
            // Never let the hook take Lossless Scaling down.
            LS2LSFG4.UiHook.Log.Write("Initialize failed: " + ex);
        }
    }
}
