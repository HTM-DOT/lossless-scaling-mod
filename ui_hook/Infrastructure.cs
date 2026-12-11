using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace LS2LSFG4.UiHook
{
    internal static class Log
    {
        private static readonly object Gate = new object();

        public static string Directory
        {
            get
            {
                string over = Environment.GetEnvironmentVariable("LS2LSFG4_DATA_DIR");
                if (!string.IsNullOrEmpty(over)) return over;
                return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "LS2LSFG4");
            }
        }

        public static void Write(string message)
        {
            try
            {
                lock (Gate)
                {
                    System.IO.Directory.CreateDirectory(Directory);
                    string file = Path.Combine(Directory, "uihook.log");
                    var info = new FileInfo(file);
                    if (info.Exists && info.Length > 512 * 1024) info.Delete();
                    File.AppendAllText(file, DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff") + " " + message + Environment.NewLine);
                }
            }
            catch
            {
                // Logging must never throw.
            }
        }
    }

    /// <summary>
    /// Per-profile variant flags (bit 1 = LS2, bit 2 = LSFG 4, bit 4 = LSFG 5, bit 16 = LS3, bit 32 = LS3 forced to
    /// its Eco tier), persisted outside the app's own
    /// XML settings so LosslessScaling.dll's XmlSerializer never sees an unknown enum value.
    /// </summary>
    internal static class VariantStore
    {
        public const int BitLs2 = 1;
        public const int BitLsfg4 = 2;
        public const int BitLsfg5 = 4;
        public const int BitLs3 = 16;
        public const int BitLs3ForceEco = 32;

        private static readonly object Gate = new object();
        private static Dictionary<string, int> _map;

        private static string FilePath => Path.Combine(Log.Directory, "profiles.txt");

        private static void EnsureLoaded()
        {
            if (_map != null) return;
            _map = new Dictionary<string, int>(StringComparer.Ordinal);
            try
            {
                if (!File.Exists(FilePath)) return;
                foreach (string line in File.ReadAllLines(FilePath, Encoding.UTF8))
                {
                    int tab = line.IndexOf('\t');
                    if (tab <= 0) continue;
                    if (int.TryParse(line.Substring(0, tab), out int bits))
                        _map[line.Substring(tab + 1)] = bits;
                }
            }
            catch (Exception ex)
            {
                Log.Write("VariantStore load failed: " + ex.Message);
            }
        }

        private static void Save()
        {
            try
            {
                System.IO.Directory.CreateDirectory(Log.Directory);
                var sb = new StringBuilder();
                foreach (var kv in _map)
                    sb.Append(kv.Value).Append('\t').Append(kv.Key).Append('\n');
                string tmp = FilePath + ".tmp";
                File.WriteAllText(tmp, sb.ToString(), new UTF8Encoding(false));
                File.Move(tmp, FilePath, true);
            }
            catch (Exception ex)
            {
                Log.Write("VariantStore save failed: " + ex.Message);
            }
        }

        public static int Get(string key)
        {
            if (key == null) return 0;
            lock (Gate)
            {
                EnsureLoaded();
                return _map.TryGetValue(key, out int bits) ? bits : 0;
            }
        }

        public static void Set(string key, int bit, bool on)
        {
            if (key == null) return;
            lock (Gate)
            {
                EnsureLoaded();
                _map.TryGetValue(key, out int bits);
                int next = on ? (bits | bit) : (bits & ~bit);
                if (next == bits) return;
                if (next == 0) _map.Remove(key); else _map[key] = next;
                Save();
            }
        }
    }

    /// <summary>Reflection access to LosslessScaling.dll members (names verified with REA).</summary>
    internal static class AppReflection
    {
        private const BindingFlags Inst = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

        public static object GetField(object target, string name)
        {
            if (target == null) return null;
            for (Type t = target.GetType(); t != null; t = t.BaseType)
            {
                FieldInfo f = t.GetField(name, Inst);
                if (f != null) return f.GetValue(target);
            }
            return null;
        }

        public static object GetProperty(object target, string name)
        {
            PropertyInfo p = target?.GetType().GetProperty(name, Inst);
            return p?.GetValue(target);
        }

        public static object Invoke(object target, string method, params object[] args)
        {
            if (target == null) return null;
            foreach (MethodInfo m in target.GetType().GetMethods(Inst))
            {
                if (m.Name == method && m.GetParameters().Length == args.Length)
                    return m.Invoke(target, args);
            }
            return null;
        }

        /// <summary>Stable key for a UI.Profile: Title + Path (both public string properties).</summary>
        public static string ProfileKey(object profile)
        {
            if (profile == null) return null;
            string title = GetProperty(profile, "Title") as string ?? "";
            string path = GetProperty(profile, "Path") as string ?? "";
            return title + "\u001f" + path;
        }
    }

    /// <summary>Bridge to the native proxy (Lossless.dll, mod API version 2 = LS2/LSFG 4, 3 = + LSFG 5).</summary>
    internal static unsafe class NativeBridge
    {
        public const uint CapLs2 = 1u;
        public const uint CapLsfg4 = 2u;
        public const uint CapLsfg5 = 4u;
        public const uint CapLs3 = 8u;

        public static int Version { get; private set; }

        /// <summary>Variants the native DLL can run (LsModGetCapabilities, or derived from Version on older DLLs).</summary>
        public static uint Capabilities { get; private set; }

        [DllImport("Lossless.dll", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        private static extern uint LsModGetCapabilities();

        /// <summary>What an older DLL without LsModGetCapabilities runs: LS2 + LSFG 4, + LSFG 5 from API 3.</summary>
        internal static uint FallbackCapabilities(int version) => CapLs2 | CapLsfg4 | (version >= 3 ? CapLsfg5 : 0u);

        [DllImport("Lossless.dll", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        private static extern int LsModGetApiVersion();

        [DllImport("Lossless.dll", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        private static extern void LsModRegisterVariantResolver(delegate* unmanaged[Cdecl]<int> resolver);

        public static bool TryConnect()
        {
            try
            {
                int version = LsModGetApiVersion();
                Version = version;
                if (version < 2)
                {
                    Log.Write("Native mod API version " + version + " < 2: UI left untouched.");
                    return false;
                }
                try
                {
                    Capabilities = LsModGetCapabilities();
                }
                catch (EntryPointNotFoundException)
                {
                    Capabilities = FallbackCapabilities(version); // older Lossless.dll: no LS3
                }
                LsModRegisterVariantResolver(&ResolveForNative);
                Log.Write("Connected to native LS2/LSFG4 mod (API " + version + ", capabilities " + Capabilities + ").");
                return true;
            }
            catch (Exception ex)
            {
                // Vanilla Lossless.dll (no mod exports) or missing DLL: keep the original UI.
                Log.Write("Native LS2/LSFG4 mod not found (" + ex.GetType().Name + "): UI left untouched.");
                return false;
            }
        }

        [UnmanagedCallersOnly(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static int ResolveForNative()
        {
            try
            {
                return ProfileResolver.ResolveBitsForApply();
            }
            catch
            {
                return -1;
            }
        }
    }

    internal static class ProfileResolver
    {
        [DllImport("user32.dll")]
        private static extern IntPtr GetForegroundWindow();

        /// <summary>Main window (UI.MainWindow), captured on the UI thread.</summary>
        public static volatile object MainWindow;

        /// <summary>Profile shown in the profile editor, refreshed on the UI thread.</summary>
        public static volatile object UiSelectedProfile;

        /// <summary>
        /// Called by the native ApplySettings thunk, on whatever thread LosslessScaling.dll calls
        /// ApplySettings from. Mirrors MainWindow.ActivateCore / ProfileChanged (REA/IL):
        ///   ProfileChanged re-applies ActivatedProfile;
        ///   ActivateCore applies FindProfileForWindow(hwnd ?? foreground) ?? GetSelectedProfile()
        ///   and only afterwards stores ActivatedProfile.
        /// No DependencyProperty is touched here, so it is safe off the UI thread.
        /// </summary>
        public static int ResolveBitsForApply()
        {
            object mw = MainWindow;
            if (mw == null) return -1;
            object profile = AppReflection.GetField(mw, "ActivatedProfile");
            if (profile == null)
            {
                profile = AppReflection.Invoke(mw, "FindProfileForWindow", GetForegroundWindow());
            }
            if (profile == null)
            {
                profile = UiSelectedProfile;
            }
            if (profile == null) return -1;
            return VariantStore.Get(AppReflection.ProfileKey(profile));
        }
    }
}
