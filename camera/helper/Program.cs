// MirrorCall Camera helper: starts the camera and the link from mirrorcall.site, and shows a small
// icon next to the clock. Started at sign-in by the installer, or from the website's
// "Start MirrorCall Camera" button (mirrorcall-camera: link). It takes no other input.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Threading;
using System.Windows.Forms;

namespace MirrorCallCamera
{
    static class Program
    {
        public const string StudioUrl = "https://mirrorcall.site/studio";

        [STAThread]
        static int Main(string[] args)
        {
            using (var single = new Mutex(true, @"Local\MirrorCallCameraHelper", out bool first))
            {
                if (!first) return 0;   // already running: nothing more to do
                Log.Write("start " + Server.Version + " args: " + string.Join(" ", args));
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                var quiet = Array.IndexOf(args, "--tray") >= 0;
                using (var ctx = new TrayContext(quiet))
                    Application.Run(ctx);
                Log.Write("exit");
                return 0;
            }
        }
    }

    sealed class TrayContext : ApplicationContext
    {
        readonly NotifyIcon _icon;
        readonly Camera _camera = new Camera();
        readonly Server _server;
        readonly ToolStripMenuItem _statusItem;
        readonly System.Windows.Forms.Timer _timer;
        readonly SynchronizationContext _ui;
        string _problem;

        public TrayContext(bool quiet)
        {
            _ui = SynchronizationContext.Current ?? new WindowsFormsSynchronizationContext();
            _server = new Server(_camera);
            var menu = new ContextMenuStrip();
            _statusItem = new ToolStripMenuItem("Starting…") { Enabled = false };
            menu.Items.Add(_statusItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Open the MirrorCall studio", null, (s, e) => Open(Program.StudioUrl));
            menu.Items.Add("Open the log", null, (s, e) => Open(Log.PathName));
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Quit MirrorCall Camera", null, (s, e) => ExitThread());
            _icon = new NotifyIcon { Icon = MakeIcon(), Text = Camera.DeviceName, ContextMenuStrip = menu, Visible = true };
            _icon.DoubleClick += (s, e) => Open(Program.StudioUrl);

            string problem = null;
            if (!_camera.Start()) problem = _camera.Error;
            if (!_server.Start(out var err)) problem = problem ?? err;
            _server.Changed += () => _ui.Post(__ => Refresh(), null);
            if (problem != null)
            {
                Log.Write("problem: " + problem);
                _icon.ShowBalloonTip(15000, Camera.DeviceName, problem, ToolTipIcon.Warning);
            }
            else if (!quiet)
            {
                _icon.ShowBalloonTip(6000, Camera.DeviceName + " is on",
                    "Start your look on mirrorcall.site, then pick \"" + Camera.DeviceName + "\" in your call app.", ToolTipIcon.Info);
            }
            _timer = new System.Windows.Forms.Timer { Interval = 2000 };
            _timer.Tick += (s, e) => Refresh();
            _timer.Start();
            _problem = problem;
            Refresh();
        }

        void Refresh()
        {
            string text;
            if (_problem != null) text = "Problem: " + _problem;
            else if (!_camera.Running) text = "Camera off: " + (_camera.Error ?? "");
            else
            {
                text = _server.Status;
                if (_camera.InUse()) text += " · a call app is using the camera";
            }
            _statusItem.Text = text.Length > 120 ? text.Substring(0, 117) + "…" : text;
            var tip = Camera.DeviceName + ": " + (_server.ActiveOrigin != null ? "live from the website" : "waiting");
            _icon.Text = tip.Length > 63 ? tip.Substring(0, 63) : tip;
        }

        static void Open(string target)
        {
            try { Process.Start(new ProcessStartInfo(target) { UseShellExecute = true }); }
            catch (Exception e) { Log.Write("open failed: " + e.Message); }
        }

        static Icon MakeIcon()
        {
            using (var b = new Bitmap(32, 32))
            {
                using (var g = Graphics.FromImage(b))
                {
                    g.SmoothingMode = SmoothingMode.AntiAlias;
                    g.Clear(Color.Transparent);
                    using (var navy = new SolidBrush(Color.FromArgb(16, 24, 64))) g.FillEllipse(navy, 1, 1, 30, 30);
                    using (var red = new SolidBrush(Color.FromArgb(225, 6, 0))) g.FillEllipse(red, 10, 10, 12, 12);
                }
                return Icon.FromHandle(b.GetHicon());
            }
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _timer?.Stop();
                _server.Dispose();
                _camera.Dispose();
                _icon.Visible = false;
                _icon.Dispose();
            }
            base.Dispose(disposing);
        }
    }

    static class Log
    {
        static readonly object Lock = new object();
        public static readonly string PathName = System.IO.Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MirrorCall Camera", "helper.log");

        public static void Write(string line)
        {
            lock (Lock)
            {
                try
                {
                    Directory.CreateDirectory(System.IO.Path.GetDirectoryName(PathName));
                    var fi = new FileInfo(PathName);
                    if (fi.Exists && fi.Length > 512 * 1024) File.Delete(PathName);
                    File.AppendAllText(PathName, DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + "  " + line + Environment.NewLine);
                }
                catch { }
            }
        }
    }
}
