// MirrorCall Camera helper: the link from mirrorcall.site.
// A tiny WebSocket server on 127.0.0.1 only (never reachable from other computers). A connection is
// accepted only when the browser says it comes from the MirrorCall website (Origin header, which web
// pages cannot fake) and was addressed to this computer itself (Host header, against DNS tricks).
// Messages: one text "hello", then JPEG pictures as binary messages. The helper answers with short
// status messages. Nothing else is accepted.
using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace MirrorCallCamera
{
    public sealed class Server : IDisposable
    {
        public const int Port = 47823;
        public const string Version = "1.0.0";

        // Only these pages may send pictures. Exact matches (scheme + host), nothing else.
        public static readonly HashSet<string> AllowedOrigins = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "https://mirrorcall.site",
            "https://www.mirrorcall.site",
            "https://mirrorcall-web.vercel.app",      // the website's own Vercel address
            "https://mirrorcall-camtest.vercel.app",  // the test copy
        };
        static readonly HashSet<string> AllowedHosts = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "127.0.0.1:" + Port, "localhost:" + Port,
        };
        const int MaxHeaderBytes = 8192;
        const int MaxMessageBytes = 4 * 1024 * 1024;

        readonly Camera _camera;
        TcpListener _listener;
        Thread _acceptThread;
        volatile bool _stopping;
        Client _active;
        readonly object _lock = new object();

        public string Status { get; private set; } = "Waiting for mirrorcall.site";
        public string ActiveOrigin => _active?.Origin;
        public event Action Changed;

        public Server(Camera camera) { _camera = camera; }

        public bool Start(out string error)
        {
            error = null;
            try
            {
                _listener = new TcpListener(IPAddress.Loopback, Port);
                _listener.Server.ExclusiveAddressUse = true;
                _listener.Start();
            }
            catch (SocketException e)
            {
                error = "Port " + Port + " is in use by another program (" + e.SocketErrorCode + "). Is MirrorCall Camera already open?";
                return false;
            }
            _acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "accept" };
            _acceptThread.Start();
            Log.Write("listening on 127.0.0.1:" + Port);
            return true;
        }

        void AcceptLoop()
        {
            while (!_stopping)
            {
                TcpClient tcp;
                try { tcp = _listener.AcceptTcpClient(); }
                catch { if (_stopping) return; Thread.Sleep(100); continue; }
                var t = new Thread(() => Handle(tcp)) { IsBackground = true, Name = "client" };
                t.Start();
            }
        }

        sealed class Client
        {
            public TcpClient Tcp;
            public NetworkStream Stream;
            public string Origin;
            public readonly object SendLock = new object();
            public volatile bool Closed;
        }

        void Handle(TcpClient tcp)
        {
            var c = new Client { Tcp = tcp };
            try
            {
                tcp.NoDelay = true;
                tcp.ReceiveTimeout = 30000;    // a sender that goes quiet for 30 s is dropped
                c.Stream = tcp.GetStream();
                if (!Handshake(c)) return;

                Client old;
                lock (_lock) { old = _active; _active = c; }
                if (old != null) Close(old, 1000, "replaced by a newer page");
                SetStatus("Connected to " + new Uri(c.Origin).Host);
                Log.Write("connected: " + c.Origin);
                ReadLoop(c);
            }
            catch (Exception e) when (e is IOException || e is SocketException || e is ObjectDisposedException)
            {
                // page closed or network ended
            }
            catch (Exception e) { Log.Write("client error: " + e.Message); }
            finally
            {
                bool wasActive;
                lock (_lock) { wasActive = _active == c; if (wasActive) _active = null; }
                try { tcp.Close(); } catch { }
                if (wasActive)
                {
                    Log.Write("disconnected");
                    SetStatus("Waiting for mirrorcall.site");
                }
            }
        }

        void SetStatus(string s) { Status = s; try { Changed?.Invoke(); } catch { } }

        // ---- HTTP upgrade ------------------------------------------------------------------

        bool Handshake(Client c)
        {
            var buf = new MemoryStream();
            var one = new byte[1];
            while (true)
            {
                int n = c.Stream.Read(one, 0, 1);
                if (n == 0) return false;
                buf.WriteByte(one[0]);
                if (buf.Length > MaxHeaderBytes) { Reject(c, 431, "Request Header Fields Too Large"); return false; }
                var len = buf.Length;
                if (len >= 4)
                {
                    var b = buf.GetBuffer();
                    if (b[len - 4] == '\r' && b[len - 3] == '\n' && b[len - 2] == '\r' && b[len - 1] == '\n') break;
                }
            }
            var text = Encoding.ASCII.GetString(buf.GetBuffer(), 0, (int)buf.Length);
            var lines = text.Split(new[] { "\r\n" }, StringSplitOptions.None);
            var req = lines[0].Split(' ');
            var h = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 1; i < lines.Length; i++)
            {
                int k = lines[i].IndexOf(':');
                if (k > 0) h[lines[i].Substring(0, k).Trim()] = lines[i].Substring(k + 1).Trim();
            }
            string Get(string name) => h.TryGetValue(name, out var v) ? v : "";

            if (req.Length < 3 || req[0] != "GET") { Reject(c, 405, "Method Not Allowed"); return false; }
            if (!AllowedHosts.Contains(Get("Host"))) { Log.Write("refused: host " + Get("Host")); Reject(c, 403, "Forbidden"); return false; }
            var origin = Get("Origin");
            if (!AllowedOrigins.Contains(origin)) { Log.Write("refused: origin '" + origin + "'"); Reject(c, 403, "Forbidden"); return false; }
            if (Get("Upgrade").ToLowerInvariant() != "websocket" || Get("Sec-WebSocket-Version") != "13") { Reject(c, 400, "Bad Request"); return false; }
            var key = Get("Sec-WebSocket-Key");
            if (key.Length < 16 || key.Length > 64) { Reject(c, 400, "Bad Request"); return false; }

            string accept;
            using (var sha = SHA1.Create())
                accept = Convert.ToBase64String(sha.ComputeHash(Encoding.ASCII.GetBytes(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")));
            var resp = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" +
                       "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
            var bytes = Encoding.ASCII.GetBytes(resp);
            c.Stream.Write(bytes, 0, bytes.Length);
            c.Origin = origin;
            return true;
        }

        static void Reject(Client c, int code, string reason)
        {
            try
            {
                var b = Encoding.ASCII.GetBytes("HTTP/1.1 " + code + " " + reason + "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                c.Stream.Write(b, 0, b.Length);
            }
            catch { }
        }

        // ---- WebSocket messages ------------------------------------------------------------

        void ReadLoop(Client c)
        {
            var message = new MemoryStream();
            int messageOp = 0;
            DateTime lastStatus = DateTime.MinValue;
            while (!c.Closed && !_stopping)
            {
                var head = ReadExactly(c.Stream, 2);
                bool fin = (head[0] & 0x80) != 0;
                int op = head[0] & 0x0F;
                bool masked = (head[1] & 0x80) != 0;
                long len = head[1] & 0x7F;
                if (len == 126) { var e = ReadExactly(c.Stream, 2); len = (e[0] << 8) | e[1]; }
                else if (len == 127)
                {
                    var e = ReadExactly(c.Stream, 8);
                    len = 0;
                    for (int i = 0; i < 8; i++) len = (len << 8) | e[i];
                }
                if (!masked) { Close(c, 1002, "frames from a page must be masked"); return; }
                if (len < 0 || len > MaxMessageBytes || message.Length + len > MaxMessageBytes) { Close(c, 1009, "picture too big"); return; }
                var mask = ReadExactly(c.Stream, 4);
                var payload = ReadExactly(c.Stream, (int)len);
                for (int i = 0; i < payload.Length; i++) payload[i] ^= mask[i & 3];

                if (op >= 8)   // control frames
                {
                    if (op == 8) { Close(c, 1000, ""); return; }
                    if (op == 9) Send(c, 10, payload);
                    continue;
                }
                if (op != 0) { messageOp = op; message.SetLength(0); }
                message.Write(payload, 0, payload.Length);
                if (!fin) continue;

                var data = message.ToArray();
                message.SetLength(0);
                if (messageOp == 1) OnText(c, Encoding.UTF8.GetString(data));
                else if (messageOp == 2) OnPicture(data);

                if ((DateTime.UtcNow - lastStatus).TotalSeconds >= 1)
                {
                    lastStatus = DateTime.UtcNow;
                    SendStatus(c, "status");
                }
            }
        }

        void OnText(Client c, string text)
        {
            if (text.IndexOf("\"hello\"", StringComparison.Ordinal) >= 0) SendStatus(c, "hello");
        }

        void OnPicture(byte[] jpeg)
        {
            // JPEG only: starts with FF D8. Size is limited above; Windows decodes it.
            if (jpeg.Length < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8) return;
            try
            {
                using (var ms = new MemoryStream(jpeg))
                using (var img = Image.FromStream(ms, false, false))
                {
                    if (img.Width < 16 || img.Height < 16 || img.Width > 3840 || img.Height > 2160) return;
                    _camera.SendLive(img);
                }
            }
            catch (Exception e) { Log.Write("picture skipped: " + e.Message); }
        }

        void SendStatus(Client c, string type)
        {
            var json = "{\"type\":\"" + type + "\",\"camera\":\"" + Camera.DeviceName + "\",\"backend\":\"" + _camera.Backend +
                       "\",\"version\":\"" + Version + "\",\"cameraOn\":" + (_camera.Running ? "true" : "false") +
                       ",\"inUse\":" + (_camera.InUse() ? "true" : "false") + "}";
            Send(c, 1, Encoding.UTF8.GetBytes(json));
        }

        static void Send(Client c, int op, byte[] payload)
        {
            if (c.Closed) return;
            var head = new MemoryStream();
            head.WriteByte((byte)(0x80 | op));
            if (payload.Length < 126) head.WriteByte((byte)payload.Length);
            else if (payload.Length <= 0xFFFF) { head.WriteByte(126); head.WriteByte((byte)(payload.Length >> 8)); head.WriteByte((byte)payload.Length); }
            else { head.WriteByte(127); for (int i = 7; i >= 0; i--) head.WriteByte((byte)((long)payload.Length >> (8 * i))); }
            lock (c.SendLock)
            {
                try
                {
                    var h = head.ToArray();
                    c.Stream.Write(h, 0, h.Length);
                    if (payload.Length > 0) c.Stream.Write(payload, 0, payload.Length);
                }
                catch { c.Closed = true; }
            }
        }

        static void Close(Client c, int code, string reason)
        {
            var r = Encoding.UTF8.GetBytes(reason ?? "");
            var p = new byte[2 + r.Length];
            p[0] = (byte)(code >> 8); p[1] = (byte)code;
            Array.Copy(r, 0, p, 2, r.Length);
            Send(c, 8, p);
            c.Closed = true;
            try { c.Tcp.Close(); } catch { }
        }

        static byte[] ReadExactly(Stream s, int n)
        {
            var b = new byte[n];
            int got = 0;
            while (got < n)
            {
                int r = s.Read(b, got, n - got);
                if (r <= 0) throw new IOException("connection closed");
                got += r;
            }
            return b;
        }

        public void Dispose()
        {
            _stopping = true;
            try { _listener?.Stop(); } catch { }
            Client a;
            lock (_lock) { a = _active; _active = null; }
            if (a != null) Close(a, 1001, "MirrorCall Camera closed");
        }
    }
}
