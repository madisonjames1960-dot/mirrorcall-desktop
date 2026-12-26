// MirrorCall Camera helper: the camera itself.
// Windows 11: MirrorCallCameraMF.dll (Media Foundation virtual camera). Windows' camera service creates the
//   shared block Global\MirrorCallCamera1 (camera/common/mccam_shm.h); we write NV12 pictures into it.
// Windows 10: MirrorCallCamera64.dll (DirectShow, softcam); we send BGR pictures with scSendFrame.
// Same layout and colours (BT.601 limited range, like webcams) as mirrorcall/mirror_camera.py.
using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Threading;

namespace MirrorCallCamera
{
    public sealed class Camera : IDisposable
    {
        public const string DeviceName = "MirrorCall Camera";
        public const int Width = 1280, Height = 720;
        const string ShmName = @"Global\MirrorCallCamera1";
        const uint Magic = 0x4D43434D, Version = 1;
        const int HeaderSize = 64;
        const int ShmSize = HeaderSize + 1920 * 1080 * 3 / 2;
        const int OffSeq = 16, OffCounter = 24, OffWriterTick = 32, OffReaderTick = 40;

        [DllImport("MirrorCallCameraMF.dll", CharSet = CharSet.Unicode)] static extern int MCCam_Start(string name);
        [DllImport("MirrorCallCameraMF.dll")] static extern void MCCam_Stop();
        [DllImport("MirrorCallCameraMF.dll")] static extern int MCCam_IsSupported();
        [DllImport("MirrorCallCamera64.dll", CallingConvention = CallingConvention.Cdecl)] static extern IntPtr scCreateCamera(int w, int h, float fps);
        [DllImport("MirrorCallCamera64.dll", CallingConvention = CallingConvention.Cdecl)] static extern void scDeleteCamera(IntPtr cam);
        [DllImport("MirrorCallCamera64.dll", CallingConvention = CallingConvention.Cdecl)] static extern void scSendFrame(IntPtr cam, IntPtr bits);
        [DllImport("MirrorCallCamera64.dll", CallingConvention = CallingConvention.Cdecl)] [return: MarshalAs(UnmanagedType.I1)] static extern bool scIsConnected(IntPtr cam);
        [DllImport("kernel32.dll")] static extern ulong GetTickCount64();

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct OSVERSIONINFOEX
        {
            public int dwOSVersionInfoSize, dwMajorVersion, dwMinorVersion, dwBuildNumber, dwPlatformId;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string szCSDVersion;
            public ushort wServicePackMajor, wServicePackMinor, wSuiteMask;
            public byte wProductType, wReserved;
        }
        [DllImport("ntdll.dll")] static extern int RtlGetVersion(ref OSVERSIONINFOEX v);

        public static int WindowsBuild()
        {
            var v = new OSVERSIONINFOEX { dwOSVersionInfoSize = Marshal.SizeOf(typeof(OSVERSIONINFOEX)) };
            return RtlGetVersion(ref v) == 0 ? v.dwBuildNumber : 0;
        }

        public string Backend { get; }      // "mf" (Windows 11) or "ds" (Windows 10)
        public string Error { get; private set; }
        public bool Running { get; private set; }
        public DateTime LastLive = DateTime.MinValue;

        readonly object _lock = new object();
        IntPtr _ds;
        MemoryMappedFile _mmf;
        MemoryMappedViewAccessor _view;
        DateTime _lastOpenTry = DateTime.MinValue;
        uint _seq;
        ulong _count;
        readonly byte[] _nv12 = new byte[Width * Height * 3 / 2];
        readonly Bitmap _frame = new Bitmap(Width, Height, PixelFormat.Format24bppRgb);
        Bitmap _waiting;
        Timer _idle;

        public Camera()
        {
            Backend = WindowsBuild() >= 22000 ? "mf" : "ds";
        }

        public bool Start()
        {
            lock (_lock)
            {
                if (Running) return true;
                try
                {
                    if (Backend == "mf")
                    {
                        if (MCCam_IsSupported() == 0) { Error = "This Windows has no virtual camera feature (Windows 11 needed)."; return false; }
                        int hr = MCCam_Start(DeviceName);
                        if (hr != 0) { Error = ExplainHr((uint)hr); return false; }
                    }
                    else
                    {
                        _ds = scCreateCamera(Width, Height, 0f);
                        if (_ds == IntPtr.Zero) { Error = "MirrorCall Camera is already in use (is the MirrorCall desktop app open?)."; return false; }
                    }
                }
                catch (DllNotFoundException) { Error = "A camera part is missing. Reinstall MirrorCall Camera."; return false; }
                catch (EntryPointNotFoundException) { Error = "A camera part is damaged. Reinstall MirrorCall Camera."; return false; }
                catch (Exception e) { Error = "MirrorCall Camera could not start: " + e.Message; return false; }
                Running = true;
                Error = null;
            }
            _idle = new Timer(_ => IdleTick(), null, 400, 400);
            Log.Write("camera on (" + Backend + ", Windows build " + WindowsBuild() + ")");
            return true;
        }

        static string ExplainHr(uint hr)
        {
            if (hr == 0x80070005) return "Windows refused the camera. Turn on Settings > Privacy & security > Camera > \"Let desktop apps access your camera\", then start MirrorCall Camera again.";
            if (hr == 0x80040154) return "The camera part is not registered. Reinstall MirrorCall Camera.";
            return "Windows could not add the camera (error 0x" + hr.ToString("X8") + ").";
        }

        // ---- pictures ----------------------------------------------------------------------

        /// <summary>One live picture from the website (any size; fitted inside 1280x720).</summary>
        public void SendLive(Image img)
        {
            LastLive = DateTime.UtcNow;
            lock (_lock)
            {
                if (!Running) return;
                using (var g = Graphics.FromImage(_frame))
                {
                    g.Clear(Color.Black);
                    g.InterpolationMode = InterpolationMode.HighQualityBilinear;
                    g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                    if (img.Width == Width && img.Height == Height)
                        g.DrawImage(img, 0, 0, Width, Height);
                    else
                    {
                        double s = Math.Min((double)Width / img.Width, (double)Height / img.Height);
                        int w = (int)Math.Round(img.Width * s), h = (int)Math.Round(img.Height * s);
                        g.DrawImage(img, (Width - w) / 2, (Height - h) / 2, w, h);
                    }
                }
                Push(_frame);
            }
        }

        void IdleTick()
        {
            try
            {
                if ((DateTime.UtcNow - LastLive).TotalSeconds < 1.0) return;
                lock (_lock)
                {
                    if (!Running) return;
                    if (_waiting == null) _waiting = MakeWaiting();
                    Push(_waiting);
                }
            }
            catch (Exception e) { Log.Write("waiting picture failed: " + e.Message); }
        }

        static Bitmap MakeWaiting()
        {
            var b = new Bitmap(Width, Height, PixelFormat.Format24bppRgb);
            using (var g = Graphics.FromImage(b))
            {
                using (var bg = new LinearGradientBrush(new Rectangle(0, 0, Width, Height), Color.FromArgb(16, 24, 48), Color.FromArgb(60, 18, 34), LinearGradientMode.Vertical))
                    g.FillRectangle(bg, 0, 0, Width, Height);
                g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
                var c = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
                using (var f1 = new Font("Segoe UI", 44, FontStyle.Bold, GraphicsUnit.Pixel))
                using (var f2 = new Font("Segoe UI", 24, FontStyle.Regular, GraphicsUnit.Pixel))
                using (var w = new SolidBrush(Color.FromArgb(235, 238, 245)))
                using (var m = new SolidBrush(Color.FromArgb(160, 170, 190)))
                {
                    g.DrawString(DeviceName, f1, w, new RectangleF(0, Height / 2 - 70, Width, 70), c);
                    g.DrawString("Start your look on mirrorcall.site to go live", f2, m, new RectangleF(0, Height / 2 + 10, Width, 40), c);
                }
            }
            return b;
        }

        void Push(Bitmap bmp)
        {
            var data = bmp.LockBits(new Rectangle(0, 0, Width, Height), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
            try
            {
                if (Backend == "ds")
                {
                    if (data.Stride == Width * 3) scSendFrame(_ds, data.Scan0);
                    return;
                }
                if (!OpenShared()) return;
                ToNv12(data.Scan0, data.Stride);
                WriteShared();
            }
            finally { bmp.UnlockBits(data); }
        }

        // BGR24 -> NV12, BT.601 limited range (same numbers as mirrorcall/mirror_camera.py).
        unsafe void ToNv12(IntPtr scan0, int stride)
        {
            byte* src = (byte*)scan0;
            fixed (byte* dst = _nv12)
            {
                byte* uv = dst + Width * Height;
                for (int y = 0; y < Height; y += 2)
                {
                    byte* r0 = src + y * stride;
                    byte* r1 = r0 + stride;
                    byte* y0 = dst + y * Width;
                    byte* y1 = y0 + Width;
                    byte* uvRow = uv + (y / 2) * Width;
                    for (int x = 0; x < Width; x += 2)
                    {
                        int sr = 0, sg = 0, sb = 0;
                        for (int k = 0; k < 4; k++)
                        {
                            byte* p = (k < 2 ? r0 : r1) + (x + (k & 1)) * 3;
                            int b = p[0], g = p[1], r = p[2];
                            int yy = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
                            (k < 2 ? y0 : y1)[x + (k & 1)] = (byte)yy;
                            sr += r; sg += g; sb += b;
                        }
                        sr = (sr + 2) >> 2; sg = (sg + 2) >> 2; sb = (sb + 2) >> 2;
                        int u = ((-38 * sr - 74 * sg + 112 * sb + 128) >> 8) + 128;
                        int v = ((112 * sr - 94 * sg - 18 * sb + 128) >> 8) + 128;
                        uvRow[x] = (byte)(u < 0 ? 0 : u > 255 ? 255 : u);
                        uvRow[x + 1] = (byte)(v < 0 ? 0 : v > 255 ? 255 : v);
                    }
                }
            }
        }

        // The block appears when a call app first opens the camera (Windows' camera service makes it).
        bool OpenShared()
        {
            if (_view != null) return true;
            if ((DateTime.UtcNow - _lastOpenTry).TotalSeconds < 0.5) return false;
            _lastOpenTry = DateTime.UtcNow;
            try
            {
                _mmf = MemoryMappedFile.OpenExisting(ShmName, MemoryMappedFileRights.ReadWrite);
                _view = _mmf.CreateViewAccessor(0, ShmSize, MemoryMappedFileAccess.ReadWrite);
            }
            catch (Exception)
            {
                _view?.Dispose(); _view = null;
                _mmf?.Dispose(); _mmf = null;
                return false;
            }
            _view.Write(0, Magic);
            _view.Write(4, Version);
            _view.Write(8, (uint)Width);
            _view.Write(12, (uint)Height);
            _seq = _view.ReadUInt32(OffSeq);
            Log.Write("a call app opened MirrorCall Camera");
            return true;
        }

        void WriteShared()
        {
            _seq = (_seq + 1) | 1;                       // odd: writing
            _view.Write(OffSeq, _seq);
            _view.WriteArray(HeaderSize, _nv12, 0, _nv12.Length);
            _count++;
            _view.Write(OffCounter, _count);
            _seq++;                                       // even: complete
            _view.Write(OffSeq, _seq);
            _view.Write(OffWriterTick, GetTickCount64());
        }

        /// <summary>True when a call app is taking pictures right now.</summary>
        public bool InUse()
        {
            try
            {
                lock (_lock)
                {
                    if (!Running) return false;
                    if (Backend == "ds") return _ds != IntPtr.Zero && scIsConnected(_ds);
                    return _view != null && GetTickCount64() - _view.ReadUInt64(OffReaderTick) < 2000;
                }
            }
            catch { return false; }
        }

        public void Dispose()
        {
            _idle?.Dispose();
            lock (_lock)
            {
                if (!Running) return;
                Running = false;
                try
                {
                    _view?.Dispose(); _view = null;
                    _mmf?.Dispose(); _mmf = null;
                    if (Backend == "mf") MCCam_Stop();
                    else if (_ds != IntPtr.Zero) { scDeleteCamera(_ds); _ds = IntPtr.Zero; }
                }
                catch (Exception e) { Log.Write("camera stop failed: " + e.Message); }
            }
            Log.Write("camera off");
        }
    }
}
