// End-to-end harness for LS2LSFG4.UiHook.dll + the native proxy (Lossless.dll).
// It reproduces only what the hook touches in LosslessScaling.dll 3.2.2.0 (names/semantics
// verified with REA + IL): UI.MainWindow {ProfileList, ActivatedProfile, GetSelectedProfile,
// ProfileChanged, FindProfileForWindow}, UI.Pages.ProfilePage {ScalingType, FrameGeneration}
// with SelectedIndex == (int)enum handlers, and ApplySettings' 33-argument P/Invoke.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;

namespace UI
{
    public class Profile
    {
        public string Title { get; set; }
        public string Path { get; set; }
        public int ScalingType { get; set; }
        public int FrameGeneration { get; set; }
    }

    internal static class Core
    {
        [DllImport("Lossless.dll", CallingConvention = CallingConvention.Cdecl)]
        public static extern void ApplySettings(int scalingMode, int scalingFitMode, int scalingType, int scalingSubtype,
            float scaleFactor, bool resizeBeforeScale, int sharpness, bool VRS, int frameGenerationType, int frameGenerationSize,
            int frameGenerationMode, float frameGenerationMultiplier, float frameGenerationTarget, int frameGenerationFlowScale,
            bool clipCursor, bool cursorSensitivity, bool hideCursor, bool scaleCursor, int syncMode, int maxFrameLatency,
            bool gsyncSupport, bool hdrSupport, int captureApi, int queueTarget, bool drawFps, int gpuId, int displayId,
            int captureOffsetLeft, int captureOffsetTop, int captureOffsetRight, int captureOffsetBottom, bool multiDisplayMode,
            int setupPhase);

        [DllImport("Lossless.dll", CallingConvention = CallingConvention.Cdecl)]
        public static extern int LsModGetActiveVariants();
    }

    public class MainWindow : Window
    {
        // Field names identical to LosslessScaling.dll.
        internal ListBox ProfileList;
        internal Profile ActivatedProfile;
        internal readonly List<Profile> Profiles = new List<Profile>
        {
            new Profile { Title = "Default", Path = "", ScalingType = 1, FrameGeneration = 1 },
            new Profile { Title = "Roblox", Path = "RobloxPlayerBeta.exe", ScalingType = 1, FrameGeneration = 1 },
            // Pre-seeded in profiles.txt before the hook loads (legacy / mixed bit patterns).
            new Profile { Title = "Legacy", Path = "legacy.exe", ScalingType = 1, FrameGeneration = 1 },
            new Profile { Title = "Old", Path = "old.exe", ScalingType = 1, FrameGeneration = 1 },
        };
        internal UI.Pages.ProfilePage Page;
        public int LastAppliedVariants = -99;
        public int ApplyCount;

        public MainWindow()
        {
            Title = "UiHarness";
            Width = 600; Height = 300; Left = -20000; Top = -20000;
            ShowActivated = false; ShowInTaskbar = false;
            var root = new StackPanel();
            ProfileList = new ListBox();
            foreach (var p in Profiles) ProfileList.Items.Add(p.Title);
            ProfileList.SelectedIndex = 0;
            ProfileList.SelectionChanged += (s, e) => Page.ApplyProfileToUI(GetSelectedProfile());
            Page = new UI.Pages.ProfilePage(this);
            root.Children.Add(ProfileList);
            root.Children.Add(Page);
            Content = root;
        }

        private Profile GetSelectedProfile() => Profiles[Math.Max(0, ProfileList.SelectedIndex)];

        private Profile FindProfileForWindow(IntPtr hwnd) => null;

        internal void ProfileChanged()
        {
            // Mirrors MainWindow.ProfileChanged -> ApplyProfileToCore(ActivatedProfile).
            Profile p = ActivatedProfile ?? GetSelectedProfile();
            Core.ApplySettings(0, 0, p.ScalingType, 0, 1.0f, false, 0, false, p.FrameGeneration, 0, 0, 2.0f, 60.0f, 100,
                false, false, false, false, 1, 1, false, false, 1, 1, false, 0, 0, 0, 0, 0, 0, false, 0);
            LastAppliedVariants = Core.LsModGetActiveVariants();
            ++ApplyCount;
        }
    }
}

namespace UI.Pages
{
    public class ProfilePage : UserControl
    {
        internal ComboBox ScalingType;
        internal ComboBox FrameGeneration;
        private readonly MainWindow _mw;
        private bool _applying;

        public ProfilePage(MainWindow mw)
        {
            _mw = mw;
            var panel = new StackPanel();
            ScalingType = new ComboBox { Width = 200 };
            foreach (string s in new[] { "Off", "LS1", "FSR", "NIS", "SGSR", "Bicubic CAS", "Anime4K", "xBR", "Sharp Bilinear", "Integer", "Nearest" })
                ScalingType.Items.Add(new ComboBoxItem { Content = s });
            FrameGeneration = new ComboBox { Width = 200 };
            foreach (string s in new[] { "Off", "LSFG 3.1", "LSFG 2.3", "LSFG 1.1" })
                FrameGeneration.Items.Add(new ComboBoxItem { Content = s });
            ScalingType.SelectionChanged += ScalingType_SelectionChanged;
            FrameGeneration.SelectionChanged += FrameGeneration_SelectionChanged;
            panel.Children.Add(ScalingType);
            var card = new Border { Child = FrameGeneration }; // exercises the Decorator placement path
            panel.Children.Add(card);
            Content = panel;
            ApplyProfileToUI(mw.Profiles[0]);
        }

        internal void ApplyProfileToUI(Profile p)
        {
            _applying = true;
            ScalingType.SelectedIndex = p.ScalingType;
            FrameGeneration.SelectedIndex = p.FrameGeneration;
            _applying = false;
        }

        private Profile Selected() => _mw.Profiles[Math.Max(0, _mw.ProfileList.SelectedIndex)];

        private void ScalingType_SelectionChanged(object sender, SelectionChangedEventArgs e)
        {
            if (!IsLoaded || _applying) return;
            Selected().ScalingType = ScalingType.SelectedIndex; // set_ScalingType(SelectedIndex)
            _mw.ProfileChanged();
        }

        private void FrameGeneration_SelectionChanged(object sender, SelectionChangedEventArgs e)
        {
            if (!IsLoaded || _applying) return;
            Selected().FrameGeneration = FrameGeneration.SelectedIndex;
            _mw.ProfileChanged();
        }
    }
}

namespace UI
{
    public static class HarnessProgram
    {
        private static int _failures;
        private static readonly List<string> Report = new List<string>();

        private static void Check(bool cond, string what)
        {
            Report.Add((cond ? "[PASS] " : "[FAIL] ") + what);
            if (!cond) ++_failures;
        }

        // profiles.txt lines written before the hook reads them: LS3 + Eco flag + LSFG 5 (16|32|4), a pre-LS3
        // LS2 + LSFG 4 profile (1|2), and a junk line that must be ignored.
        private const int LegacyBits = 16 | 32 | 4;
        private const int OldBits = 1 | 2;

        private static void SeedProfiles()
        {
            string dir = Environment.GetEnvironmentVariable("LS2LSFG4_DATA_DIR");
            if (string.IsNullOrEmpty(dir)) return;
            Directory.CreateDirectory(dir);
            File.WriteAllText(System.IO.Path.Combine(dir, "profiles.txt"),
                LegacyBits + "\tLegacy\u001flegacy.exe\n" + OldBits + "\tOld\u001fold.exe\nnot-a-number\tJunk\n");
        }

        private static int StoredBits(string title)
        {
            string store = System.IO.Path.Combine(Environment.GetEnvironmentVariable("LS2LSFG4_DATA_DIR") ?? "", "profiles.txt");
            if (!File.Exists(store)) return -1;
            foreach (string line in File.ReadAllLines(store))
            {
                int tab = line.IndexOf('\t');
                if (tab > 0 && line.Substring(tab + 1).StartsWith(title + "\u001f") && int.TryParse(line.Substring(0, tab), out int b))
                    return b;
            }
            return 0; // no line = no variant bits
        }

        private static object HookMember(string type, string member, params object[] args)
        {
            var asm = AppDomain.CurrentDomain.GetAssemblies().FirstOrDefault(a => a.GetName().Name == "LS2LSFG4.UiHook");
            var t = asm?.GetType(type);
            if (t == null) return null;
            const System.Reflection.BindingFlags F = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public |
                                                     System.Reflection.BindingFlags.NonPublic;
            var m = t.GetMethod(member, F);
            if (m != null) return m.Invoke(null, args);
            return t.GetProperty(member, F)?.GetValue(null);
        }

        [STAThread]
        public static int Main()
        {
            SeedProfiles();
            var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
            var mw = new MainWindow();
            int exitCode = 2;
            var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(250) };
            int ticks = 0;
            timer.Tick += (s, e) =>
            {
                ++ticks;
                ComboBox ovScaling = FindOverlay(mw.Page.ScalingType);
                ComboBox ovFg = FindOverlay(mw.Page.FrameGeneration);
                if ((ovScaling == null || ovFg == null) && ticks < 80) return; // wait for the hook (<= 20 s)
                timer.Stop();
                try
                {
                    RunScenario(mw, ovScaling, ovFg);
                }
                catch (Exception ex)
                {
                    Check(false, "scenario threw: " + ex);
                }
                exitCode = _failures == 0 ? 0 : 1;
                File.WriteAllLines(System.IO.Path.Combine(AppContext.BaseDirectory, "ui_harness_report.txt"), Report);
                foreach (string line in Report) Console.WriteLine(line);
                app.Shutdown(exitCode);
            };
            mw.Loaded += (s, e) => timer.Start();
            mw.Show();
            app.Run();
            return exitCode;
        }

        private static ComboBox FindOverlay(ComboBox orig)
        {
            if (orig.Visibility != Visibility.Collapsed) return null;
            var parent = LogicalTreeHelper.GetParent(orig);
            if (parent is Panel p)
                return p.Children.OfType<ComboBox>().FirstOrDefault(c => !ReferenceEquals(c, orig));
            return null;
        }

        private static string Text(ComboBox c, int i) => ((ComboBoxItem)c.Items[i]).Content?.ToString();

        private static void Pump()
        {
            var frame = new DispatcherFrame();
            Dispatcher.CurrentDispatcher.BeginInvoke(DispatcherPriority.ContextIdle, new Action(() => frame.Continue = false));
            Dispatcher.PushFrame(frame);
        }

        private static void RunScenario(MainWindow mw, ComboBox ovScaling, ComboBox ovFg)
        {
            Check(ovScaling != null && ovFg != null, "hook replaced both lists with overlays (original hidden)");
            if (ovScaling == null || ovFg == null) return;

            ComboBox st = mw.Page.ScalingType, fg = mw.Page.FrameGeneration;
            Check(Convert.ToUInt32(HookMember("LS2LSFG4.UiHook.NativeBridge", "Capabilities")) == 15u,
                  "LsModGetCapabilities = LS2|LSFG4|LSFG5|LS3 (15)");
            Check(Convert.ToUInt32(HookMember("LS2LSFG4.UiHook.NativeBridge", "FallbackCapabilities", 2)) == 3u &&
                  Convert.ToUInt32(HookMember("LS2LSFG4.UiHook.NativeBridge", "FallbackCapabilities", 3)) == 7u,
                  "older DLL without LsModGetCapabilities: LS2+LSFG4 (API 2), +LSFG5 (API 3), never LS3");
            Check(ovScaling.Items.Count == st.Items.Count + 2, "scaling overlay has two extra entries (LS3, LS2)");
            Check(Text(ovScaling, 0) == "Off" && Text(ovScaling, 1) == "LS3" && Text(ovScaling, 2) == "LS2" &&
                  Text(ovScaling, 3) == "LS1" && Text(ovScaling, 4) == "FSR",
                  "scaling order: Off, LS3, LS2, LS1, FSR ... (LS1 kept)");
            Check(ovFg.Items.Count == fg.Items.Count + 2, "frame-gen overlay has two extra entries (API 3)");
            Check(Text(ovFg, 0) == "Off" && Text(ovFg, 1) == "LSFG 5" && Text(ovFg, 2) == "LSFG 4" && Text(ovFg, 3) == "LSFG 3.1",
                  "frame-gen order: Off, LSFG 5, LSFG 4, LSFG 3.1 ... (LSFG 3.1 kept)");
            Check(ovScaling.SelectedIndex == 3 && ovFg.SelectedIndex == 3, "fresh profile shows LS1 / LSFG 3.1 (no variant)");

            ovScaling.SelectedIndex = 2; Pump();
            Check(st.SelectedIndex == 1 && mw.Profiles[0].ScalingType == 1, "choosing LS2 keeps the profile enum at LS1 (=1)");
            Check((mw.LastAppliedVariants & 1) == 1, "ApplySettings -> native LS2 active");

            ovFg.SelectedIndex = 2; Pump();
            Check(fg.SelectedIndex == 1 && mw.Profiles[0].FrameGeneration == 1, "choosing LSFG 4 keeps the enum at LSFG3 (=1)");
            Check(mw.LastAppliedVariants == 3, "ApplySettings -> native LS2 + LSFG4 active");

            ovFg.SelectedIndex = 1; Pump();
            Check(fg.SelectedIndex == 1 && mw.Profiles[0].FrameGeneration == 1, "choosing LSFG 5 keeps the enum at LSFG3 (=1)");
            Check(mw.LastAppliedVariants == 5, "ApplySettings -> native LS2 + LSFG5 active (LSFG 4 bit cleared)");
            ovFg.SelectedIndex = 3; Pump();
            Check(fg.SelectedIndex == 1 && mw.LastAppliedVariants == 1, "LSFG 5 -> LSFG 3.1 clears every frame-gen variant");
            ovFg.SelectedIndex = 2; Pump();
            Check(mw.LastAppliedVariants == 3, "back to LSFG 4");

            ovScaling.SelectedIndex = 1; Pump(); // LS3
            Check(st.SelectedIndex == 1 && mw.Profiles[0].ScalingType == 1, "choosing LS3 keeps the profile enum at LS1 (=1)");
            Check(mw.LastAppliedVariants == (16 | 2), "LS3 + LSFG 4: LS2 bit cleared, LSFG 4 bit kept");
            Check(StoredBits("Default") == (16 | 2), "LS3 + LSFG 4 stored as 18");
            ovFg.SelectedIndex = 1; Pump();
            Check(mw.LastAppliedVariants == (16 | 4), "LS3 + LSFG 5");
            ovFg.SelectedIndex = 2; Pump();
            ovScaling.SelectedIndex = 2; Pump(); // LS3 -> LS2
            Check(mw.LastAppliedVariants == 3 && StoredBits("Default") == 3, "LS3 -> LS2 clears bit 16, keeps LSFG 4");
            ovScaling.SelectedIndex = 1; Pump(); // LS2 -> LS3

            int applies = mw.ApplyCount;
            ovScaling.SelectedIndex = 3; Pump(); // back to LS1: original index unchanged, flag only
            Check(st.SelectedIndex == 1 && mw.ApplyCount == applies + 1, "LS3 -> LS1 re-applies via ProfileChanged");
            Check(mw.LastAppliedVariants == 2, "LS1 + LSFG 4 -> only LSFG4 active");

            ovScaling.SelectedIndex = 4; Pump(); // FSR
            Check(st.SelectedIndex == 2 && mw.Profiles[0].ScalingType == 2, "FSR maps to enum 2");
            ovScaling.SelectedIndex = 0; Pump(); // Off
            Check(st.SelectedIndex == 0 && StoredBits("Default") == 2, "Off keeps only the frame-gen bit");

            ovScaling.SelectedIndex = 1; Pump(); // LS3 again on Default
            // Switch to the second profile (no variants) and back.
            mw.ProfileList.SelectedIndex = 1; Pump(); Pump();
            Check(ovScaling.SelectedIndex == 3 && ovFg.SelectedIndex == 3, "other profile shows LS1 / LSFG 3.1");
            mw.ProfileList.SelectedIndex = 0; Pump(); Pump();
            Check(ovScaling.SelectedIndex == 1 && ovFg.SelectedIndex == 2, "Default profile shows LS3 / LSFG 4 again");

            // Legacy profiles.txt lines.
            mw.ProfileList.SelectedIndex = 2; Pump(); Pump();
            Check(ovScaling.SelectedIndex == 1 && ovFg.SelectedIndex == 1, "legacy 16|32|4 shows LS3 / LSFG 5");
            mw.ActivatedProfile = mw.Profiles[2];
            mw.ProfileChanged();
            Check(mw.LastAppliedVariants == (16 | 4), "legacy 16|32|4 -> native LS3 + LSFG 5");
            mw.ActivatedProfile = null;
            ovScaling.SelectedIndex = 2; Pump(); // LS2 on the legacy profile
            Check(StoredBits("Legacy") == (1 | 4) && mw.LastAppliedVariants == (1 | 4), "LS2 clears bits 16 and 32, keeps LSFG 5");
            mw.ProfileList.SelectedIndex = 3; Pump(); Pump();
            Check(ovScaling.SelectedIndex == 2 && ovFg.SelectedIndex == 2, "pre-LS3 1|2 shows LS2 / LSFG 4");
            ovScaling.SelectedIndex = 1; Pump();
            Check(StoredBits("Old") == (16 | 2) && mw.LastAppliedVariants == (16 | 2), "pre-LS3 profile -> LS3 keeps LSFG 4");
            mw.ProfileList.SelectedIndex = 0; Pump(); Pump();

            // Activation path: ActivatedProfile is the second profile -> resolver must use it.
            mw.ActivatedProfile = mw.Profiles[1];
            mw.ProfileChanged();
            Check(mw.LastAppliedVariants == 0, "resolver uses ActivatedProfile (Roblox profile has no variants)");
            mw.ActivatedProfile = null;
            mw.ProfileChanged();
            Check(mw.LastAppliedVariants == (16 | 2), "resolver falls back to the selected profile");

            string store = System.IO.Path.Combine(Environment.GetEnvironmentVariable("LS2LSFG4_DATA_DIR") ?? "", "profiles.txt");
            Check(File.Exists(store) && File.ReadAllText(store).Contains("Default"), "variant flags persisted per profile");
        }
    }
}
