import json

from mirrorcall.selfcheck import run


def test_selfcheck_passes_and_writes_report(tmp_path):
    out = tmp_path / "result.json"
    assert run(str(out)) == 0
    report = json.loads(out.read_text())
    assert report["ok"] is True
    assert set(report["checks"]) == {"imports", "assets", "face_tracking", "background",
                                    "full_look_parts", "xmax_link", "window", "licence", "record"}
    assert report["checks"]["record"]["detail"].startswith("MP4 made")
    assert report["checks"]["face_tracking"]["detail"] == "478 face points found"
    assert report["checks"]["background"]["detail"] == "background picture works"
    assert report["checks"]["licence"]["detail"].startswith("computer code ")


def test_selfcheck_reports_failures(tmp_path, monkeypatch):
    import mirrorcall.selfcheck as sc

    def broken() -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(sc, "CHECKS", sc.CHECKS + [("broken", broken)])
    out = tmp_path / "result.json"
    assert sc.run(str(out)) == 1
    report = json.loads(out.read_text())
    assert report["ok"] is False and report["checks"]["broken"]["detail"] == "RuntimeError: boom"


def test_camera_check_only_when_asked(tmp_path, monkeypatch):
    import mirrorcall.selfcheck as sc

    monkeypatch.setattr(sc, "_check_virtual_camera", lambda: "sent 10 frames to 'fake'")
    monkeypatch.setattr(sc, "_check_mirrorcall_camera", lambda: "MirrorCall Camera 'fake'")
    out = tmp_path / "r.json"
    sc.run(str(out), with_camera=True)
    checks = json.loads(out.read_text())["checks"]
    assert checks["virtual_camera"]["ok"] is True and checks["mirrorcall_camera"]["ok"] is True
    sc.run(str(out))
    checks = json.loads(out.read_text())["checks"]
    assert "virtual_camera" not in checks and "mirrorcall_camera" not in checks


def test_camera_check_explains_missing_obs(tmp_path, monkeypatch):
    """On a machine without OBS or the camera parts (like the test machine) the camera checks fail clearly."""
    monkeypatch.setenv("MIRRORCALL_CAMERA_DIR", str(tmp_path))
    import mirrorcall.selfcheck as sc

    out = tmp_path / "r.json"
    assert sc.run(str(out), with_camera=True) == 1
    checks = json.loads(out.read_text())["checks"]
    assert "RuntimeError" in checks["virtual_camera"]["detail"]
    # MirrorCall Camera's parts are not installed here either: it says so plainly.
    assert checks["mirrorcall_camera"]["ok"] is False
    assert "MirrorCall Camera" in checks["mirrorcall_camera"]["detail"] or "Reinstall" in checks["mirrorcall_camera"]["detail"]
