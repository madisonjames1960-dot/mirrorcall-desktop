"""Built-in updates: only MirrorCall's own release, with the exact released installer, is ever used."""
import hashlib
import http.server
import json
import threading

import pytest
from mirrorcall import updates
from mirrorcall.updates import UpdateError


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A small update server on this computer, standing in for GitHub Releases."""
    files = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.lstrip("/")
            if name.startswith("redirect-away"):
                self.send_response(302)
                self.send_header("Location", "https://evil.example.com/x.exe")
                self.end_headers()
                return
            if name not in files:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(files[name])

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    monkeypatch.setenv("MIRRORCALL_UPDATE_BASE", base)

    def publish(version="9.9.9", payload=b"installer bytes" * 1000, url=None, **change):
        name = f"MirrorCall-Setup-{version}.exe"
        files[name] = payload
        man = {"version": version, "file": name, "url": url or base + name,
               "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
        man.update(change)
        files["update.json"] = json.dumps(man).encode()
        return man

    yield publish, files, base
    srv.shutdown()


def test_newer_signed_update_is_found_downloaded_and_checked(server):
    publish, _, _ = server
    man = publish()
    info = updates.check()
    assert info.version == "9.9.9" and info.size == man["size"]
    path = updates.download(info)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == man["sha256"]


def test_same_or_older_version_is_not_offered(server, monkeypatch):
    publish, _, _ = server
    publish(version="0.0.1")
    assert updates.check() is None
    publish(version="1.2.3")
    monkeypatch.setenv("MIRRORCALL_TEST_VERSION", "1.2.3")
    assert updates.check() is None
    monkeypatch.setenv("MIRRORCALL_TEST_VERSION", "1.2.2")
    assert updates.check().version == "1.2.3"


def test_damaged_update_information_is_refused(server):
    publish, files, _ = server
    publish(sha256="not-a-hash")
    with pytest.raises(UpdateError, match="damaged"):
        updates.check()
    publish(file="../../evil.exe")
    with pytest.raises(UpdateError, match="damaged"):
        updates.check()
    files["update.json"] = b"{not json"
    with pytest.raises(UpdateError, match="damaged"):
        updates.check()


def test_no_release_yet_is_not_a_problem(server):
    _, files, _ = server
    files.clear()
    assert updates.check() is None


def test_swapped_installer_is_refused_and_not_kept(server):
    publish, files, _ = server
    man = publish()
    info = updates.check()
    files[man["file"]] = b"X" * man["size"]                          # same size, different bytes
    with pytest.raises(UpdateError, match="does not match the released one"):
        updates.download(info)
    assert not (updates.updates_dir() / man["file"]).exists()
    assert not list(updates.updates_dir().glob("*.part"))


def test_bigger_download_than_signed_is_stopped(server):
    publish, files, _ = server
    man = publish()
    info = updates.check()
    files[man["file"]] = b"X" * (man["size"] + 10)
    with pytest.raises(UpdateError, match="bigger than expected"):
        updates.download(info)


def test_download_sent_somewhere_else_is_stopped(server):
    publish, _, base = server
    publish(url=base + "redirect-away.exe")
    info = updates.check()
    with pytest.raises(UpdateError, match="somewhere unexpected"):
        updates.download(info)


def test_real_updates_come_only_from_mirrorcalls_github_releases(monkeypatch):
    monkeypatch.delenv("MIRRORCALL_UPDATE_BASE", raising=False)
    monkeypatch.setenv("MIRRORCALL_TEST_VERSION", "0.0.1")             # ignored outside the local test
    assert updates.current_version() == updates.__version__
    assert updates.base_url() == "https://github.com/madisonjames1960-dot/mirrorcall-desktop/releases/latest/download/"
    assert not updates._allowed("http://127.0.0.1:1234/x")
    assert not updates._allowed("https://example.com/MirrorCall-Setup-9.9.9.exe")
    assert updates._allowed("https://objects.githubusercontent.com/abc")


def test_a_manifest_pointing_elsewhere_is_refused(server, monkeypatch):
    publish, files, _ = server
    publish(url="https://github.com/someone-else/app/releases/download/v9.9.9/MirrorCall-Setup-9.9.9.exe")
    data = files["update.json"]
    monkeypatch.delenv("MIRRORCALL_UPDATE_BASE")
    with pytest.raises(UpdateError, match="not MirrorCall's own"):
        updates.read_manifest(data)


def test_installer_is_asked_to_reopen_mirrorcall_and_keep_quiet(tmp_path):
    args = updates.installer_args(tmp_path / "log.txt", relaunch=True)
    assert "/relaunch=1" in args and "/SUPPRESSMSGBOXES" in args and "/NORESTART" in args


def test_your_data_is_outside_the_install_folder():
    """The installer only writes the program folder; key, twins and settings live in the user folder."""
    from mirrorcall.paths import data_dir
    from pathlib import Path
    iss = (Path(__file__).resolve().parents[1] / "installer.iss").read_text(encoding="utf-8")
    assert "{userappdata}" not in iss and "InstallDelete" not in iss and "UninstallDelete" not in iss
    assert "relaunch" in iss
    assert data_dir().exists()
