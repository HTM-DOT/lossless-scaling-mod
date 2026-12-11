using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Threading;

namespace LS2LSFG4.UiHook
{
    internal static class Entry
    {
        private static int _started;
        private static int _installed;
        private static readonly ConditionalWeakTable<FrameworkElement, object> Augmented = new ConditionalWeakTable<FrameworkElement, object>();
        private static readonly List<WeakReference<OverlayCombo>> Overlays = new List<WeakReference<OverlayCombo>>();
        private static readonly ConditionalWeakTable<object, object> HookedProfileLists = new ConditionalWeakTable<object, object>();

        public static void Start()
        {
            if (Interlocked.Exchange(ref _started, 1) != 0) return;
            Log.Write("Startup hook loaded (pid " + Environment.ProcessId + ").");
            // Wait on a background thread for the app's own WPF Application, then install on its
            // UI thread. Nothing WPF-related runs on the main thread before Main.
            var t = new Thread(WaitForApplication) { IsBackground = true, Name = "LS2LSFG4.UiHook" };
            t.Start();
        }

        private static void WaitForApplication()
        {
            try
            {
                for (int i = 0; i < 1200; ++i) // up to ~120 s
                {
                    Application app = Application.Current;
                    if (app != null)
                    {
                        app.Dispatcher.BeginInvoke(DispatcherPriority.Loaded, new Action(InstallOnUiThread));
                        return;
                    }
                    Thread.Sleep(100);
                }
                Log.Write("No WPF Application appeared; UI hook idle.");
            }
            catch (Exception ex)
            {
                Log.Write("WaitForApplication failed: " + ex);
            }
        }

        private static void InstallOnUiThread()
        {
            try
            {
                if (Interlocked.Exchange(ref _installed, 1) != 0) return;
                if (!NativeBridge.TryConnect()) return; // vanilla Lossless.dll: leave the UI alone

                EventManager.RegisterClassHandler(typeof(FrameworkElement), FrameworkElement.LoadedEvent,
                    new RoutedEventHandler(OnAnyLoaded), true);

                foreach (Window w in Application.Current.Windows)
                {
                    TryCaptureMainWindow(w);
                    ScanTree(w);
                }
                Log.Write("UI hook installed.");
            }
            catch (Exception ex)
            {
                Log.Write("InstallOnUiThread failed: " + ex);
            }
        }

        private static void OnAnyLoaded(object sender, RoutedEventArgs e)
        {
            try
            {
                if (sender is Window w)
                {
                    TryCaptureMainWindow(w);
                }
                if (sender is FrameworkElement fe && fe.GetType().FullName == "UI.Pages.ProfilePage")
                {
                    Augment(fe);
                }
            }
            catch (Exception ex)
            {
                Log.Write("OnAnyLoaded failed: " + ex);
            }
        }

        // Pages hosted in a navigation Frame are not logical children of the window, so both the
        // logical and the visual tree are walked (pages already loaded before the hook installed).
        private static void ScanTree(DependencyObject root)
        {
            var seen = new HashSet<DependencyObject>();
            var stack = new Stack<DependencyObject>();
            if (root != null) stack.Push(root);
            while (stack.Count > 0)
            {
                DependencyObject node = stack.Pop();
                if (!seen.Add(node)) continue;
                if (node is FrameworkElement fe && fe.GetType().FullName == "UI.Pages.ProfilePage" && fe.IsLoaded)
                {
                    Augment(fe);
                    continue;
                }
                foreach (object child in LogicalTreeHelper.GetChildren(node))
                {
                    if (child is DependencyObject d) stack.Push(d);
                }
                if (node is System.Windows.Media.Visual || node is System.Windows.Media.Media3D.Visual3D)
                {
                    int n = System.Windows.Media.VisualTreeHelper.GetChildrenCount(node);
                    for (int i = 0; i < n; ++i) stack.Push(System.Windows.Media.VisualTreeHelper.GetChild(node, i));
                }
                if (node is ContentControl cc && cc.Content is DependencyObject content) stack.Push(content);
            }
        }

        private static void TryCaptureMainWindow(Window w)
        {
            if (w == null || w.GetType().FullName != "UI.MainWindow") return;
            ProfileResolver.MainWindow = w;
            if (AppReflection.GetField(w, "ProfileList") is Selector list && !HookedProfileLists.TryGetValue(list, out _))
            {
                HookedProfileLists.Add(list, null);
                list.AddHandler(Selector.SelectionChangedEvent, new SelectionChangedEventHandler((s, a) => ResyncAllLater()), true);
            }
        }

        public static object CurrentUiProfile()
        {
            object mw = ProfileResolver.MainWindow;
            if (mw == null) return null;
            object profile = AppReflection.Invoke(mw, "GetSelectedProfile");
            ProfileResolver.UiSelectedProfile = profile;
            return profile;
        }

        public static void NotifyProfileChanged()
        {
            // MainWindow.ProfileChanged(): saves settings and re-applies the active profile.
            AppReflection.Invoke(ProfileResolver.MainWindow, "ProfileChanged");
        }

        private static void Augment(FrameworkElement page)
        {
            if (Augmented.TryGetValue(page, out _)) return;
            Augmented.Add(page, null);

            var scaling = AppReflection.GetField(page, "ScalingType") as ComboBox;
            var framegen = AppReflection.GetField(page, "FrameGeneration") as ComboBox;
            int made = 0;
            if (scaling != null)
            {
                var items = (NativeBridge.Capabilities & NativeBridge.CapLs3) != 0
                    ? new[] { ("LS3", VariantStore.BitLs3), ("LS2", VariantStore.BitLs2) }
                    : new[] { ("LS2", VariantStore.BitLs2) };
                // Any scaling choice also clears the LS3 Eco flag, so only one upscaler bit survives.
                var ov = OverlayCombo.TryCreate(scaling, items, VariantStore.BitLs3ForceEco);
                if (ov != null) { Overlays.Add(new WeakReference<OverlayCombo>(ov)); ++made; }
            }
            if (framegen != null)
            {
                var items = NativeBridge.Version >= 3
                    ? new[] { ("LSFG 5", VariantStore.BitLsfg5), ("LSFG 4", VariantStore.BitLsfg4) }
                    : new[] { ("LSFG 4", VariantStore.BitLsfg4) };
                var ov = OverlayCombo.TryCreate(framegen, items);
                if (ov != null) { Overlays.Add(new WeakReference<OverlayCombo>(ov)); ++made; }
            }
            Log.Write("ProfilePage augmented (" + made + " lists).");
        }

        public static void ResyncAllLater()
        {
            Dispatcher d = Application.Current?.Dispatcher;
            d?.BeginInvoke(DispatcherPriority.Background, new Action(() =>
            {
                for (int i = Overlays.Count - 1; i >= 0; --i)
                {
                    if (Overlays[i].TryGetTarget(out OverlayCombo ov)) ov.Sync();
                    else Overlays.RemoveAt(i);
                }
            }));
        }
    }

    /// <summary>
    /// Visible replacement for one of ProfilePage's ComboBoxes. It lists
    /// [item0 (Off), NEW..., item1 (LS1 / LSFG 3.1), item2, ...] and drives the original, now hidden,
    /// ComboBox whose SelectedIndex keeps meaning (int)enum for LosslessScaling.dll. Choosing a NEW entry
    /// selects item1 on the original (LS1 / LSFG3) and sets only that entry's variant bit for the profile.
    /// </summary>
    internal sealed class OverlayCombo
    {
        private readonly ComboBox _orig;
        private readonly ComboBox _overlay;
        private readonly (string Label, int Bit)[] _items; // custom entries, shown in this order after item0
        private readonly int _alsoClear;                   // extra bits of this list cleared on every choice
        private bool _syncing;

        private OverlayCombo(ComboBox orig, ComboBox overlay, (string, int)[] items, int alsoClear)
        {
            _orig = orig;
            _overlay = overlay;
            _items = items;
            _alsoClear = alsoClear;
        }

        private int N => _items.Length;

        public static OverlayCombo TryCreate(ComboBox orig, (string, int)[] items, int alsoClear = 0)
        {
            if (orig.Items.Count < 2 || items.Length == 0) return null;
            var overlay = new ComboBox();
            var oc = new OverlayCombo(orig, overlay, items, alsoClear);
            oc.CopyLook();
            if (!oc.Insert())
            {
                Log.Write("Could not place overlay for " + items[0].Item1 + "; original list kept.");
                return null;
            }
            oc.RebuildItems();
            orig.Visibility = Visibility.Collapsed;
            overlay.SelectionChanged += oc.OnOverlayChanged;
            overlay.DropDownOpened += (s, e) => oc.RebuildItems();
            orig.AddHandler(Selector.SelectionChangedEvent, new SelectionChangedEventHandler(oc.OnOrigChanged), true);
            oc.Sync();
            return oc;
        }

        private void CopyLook()
        {
            if (_orig.ReadLocalValue(FrameworkElement.StyleProperty) != DependencyProperty.UnsetValue) _overlay.Style = _orig.Style;
            _overlay.Width = _orig.Width;
            _overlay.MinWidth = _orig.MinWidth;
            _overlay.MaxWidth = _orig.MaxWidth;
            _overlay.Height = _orig.Height;
            _overlay.MinHeight = _orig.MinHeight;
            _overlay.Margin = _orig.Margin;
            _overlay.Padding = _orig.Padding;
            _overlay.HorizontalAlignment = _orig.HorizontalAlignment;
            _overlay.VerticalAlignment = _orig.VerticalAlignment;
            _overlay.HorizontalContentAlignment = _orig.HorizontalContentAlignment;
            _overlay.VerticalContentAlignment = _orig.VerticalContentAlignment;
            _overlay.FontSize = _orig.FontSize;
            _overlay.ToolTip = _orig.ToolTip;
            Grid.SetRow(_overlay, Grid.GetRow(_orig));
            Grid.SetColumn(_overlay, Grid.GetColumn(_orig));
            Grid.SetRowSpan(_overlay, Grid.GetRowSpan(_orig));
            Grid.SetColumnSpan(_overlay, Grid.GetColumnSpan(_orig));
            DockPanel.SetDock(_overlay, DockPanel.GetDock(_orig));
            _overlay.SetBinding(UIElement.IsEnabledProperty,
                new System.Windows.Data.Binding("IsEnabled") { Source = _orig, Mode = System.Windows.Data.BindingMode.OneWay });
        }

        private bool Insert()
        {
            DependencyObject parent = LogicalTreeHelper.GetParent(_orig) ?? System.Windows.Media.VisualTreeHelper.GetParent(_orig);
            switch (parent)
            {
                case Panel panel:
                {
                    int idx = panel.Children.IndexOf(_orig);
                    if (idx < 0) return false;
                    panel.Children.Insert(idx + 1, _overlay);
                    return true;
                }
                case Decorator decorator when decorator.Child == _orig:
                {
                    var grid = new Grid();
                    decorator.Child = null;
                    grid.Children.Add(_orig);
                    grid.Children.Add(_overlay);
                    decorator.Child = grid;
                    return true;
                }
                case ContentControl cc when ReferenceEquals(cc.Content, _orig):
                {
                    var grid = new Grid();
                    cc.Content = null;
                    grid.Children.Add(_orig);
                    grid.Children.Add(_overlay);
                    cc.Content = grid;
                    return true;
                }
                default:
                    return false;
            }
        }

        private static string ItemText(object item)
        {
            if (item is ComboBoxItem cbi) item = cbi.Content;
            if (item is TextBlock tb) return tb.Text;
            if (item is ContentControl cc) return cc.Content?.ToString() ?? "";
            return item?.ToString() ?? "";
        }

        private void RebuildItems()
        {
            bool prev = _syncing;
            _syncing = true;
            try
            {
                int keep = _overlay.SelectedIndex;
                _overlay.Items.Clear();
                _overlay.Items.Add(new ComboBoxItem { Content = ItemText(_orig.Items[0]) });
                foreach (var it in _items) _overlay.Items.Add(new ComboBoxItem { Content = it.Label });
                for (int i = 1; i < _orig.Items.Count; ++i)
                {
                    _overlay.Items.Add(new ComboBoxItem { Content = ItemText(_orig.Items[i]) });
                }
                _overlay.SelectedIndex = keep;
            }
            finally
            {
                _syncing = prev;
            }
        }

        private int MapToOverlay(int origIndex, int bits)
        {
            if (origIndex <= 0) return origIndex;            // -1 (none) or 0 (Off)
            if (origIndex == 1)                               // LS1/LSFG3 or one of the new variants
            {
                for (int i = 0; i < N; ++i)
                    if ((bits & _items[i].Bit) != 0) return 1 + i;
                return 1 + N;
            }
            return origIndex + N;
        }

        public void Sync()
        {
            try
            {
                object profile = Entry.CurrentUiProfile();
                int target = MapToOverlay(_orig.SelectedIndex, VariantStore.Get(AppReflection.ProfileKey(profile)));
                if (_overlay.Items.Count != _orig.Items.Count + N) RebuildItems();
                if (_overlay.SelectedIndex != target)
                {
                    _syncing = true;
                    try { _overlay.SelectedIndex = target; }
                    finally { _syncing = false; }
                }
            }
            catch (Exception ex)
            {
                Log.Write("Sync failed: " + ex.Message);
            }
        }

        private void OnOrigChanged(object sender, SelectionChangedEventArgs e)
        {
            if (!_syncing) Entry.ResyncAllLater();
        }

        private void OnOverlayChanged(object sender, SelectionChangedEventArgs e)
        {
            if (_syncing) return;
            try
            {
                int k = _overlay.SelectedIndex;
                if (k < 0) return;
                int chosen = (k >= 1 && k <= N) ? k - 1 : -1; // index into _items, -1 = an original entry
                int origTarget = k < 1 ? k : (chosen >= 0 ? 1 : k - N);
                object profile = Entry.CurrentUiProfile();
                // Store the flags first: the page handler below calls ProfileChanged -> ApplySettings,
                // and the native thunk asks ProfileResolver for this profile's bits.
                string key = AppReflection.ProfileKey(profile);
                for (int i = 0; i < N; ++i) VariantStore.Set(key, _items[i].Bit, i == chosen);
                if (_alsoClear != 0) VariantStore.Set(key, _alsoClear, false);
                _syncing = true;
                try
                {
                    if (_orig.SelectedIndex != origTarget)
                    {
                        _orig.SelectedIndex = origTarget; // ProfilePage handler saves + re-applies
                    }
                    else
                    {
                        Entry.NotifyProfileChanged();     // LS1 <-> LS2 / LSFG3 <-> LSFG4 / LSFG5 only
                    }
                }
                finally
                {
                    _syncing = false;
                }
                Log.Write(_items[0].Label + " overlay -> index " + k + " (original " + origTarget + ", variant " +
                          (chosen >= 0 ? _items[chosen].Label : "none") + ")");
            }
            catch (Exception ex)
            {
                Log.Write("OnOverlayChanged failed: " + ex);
            }
        }
    }
}
