import json

from mirrorcall.selfcheck import run


def test_selfcheck_passes_and_writes_report(tmp_path):
    out = tmp_path / "result.json"
    assert run(str(out)) == 0
    report = json.loads(out.read_text())
    assert report["ok"] is True
    assert set(report["checks"]) == {"imports", "assets", "face_tracking", "body_tracking", "background",
                                    "full_look_parts", "avatar_parts", "xmax_link", "window", "licence"}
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
    out = tmp_path / "r.json"
    sc.run(str(out), with_camera=True)
    assert json.loads(out.read_text())["checks"]["virtual_camera"]["ok"] is True
    sc.run(str(out))
    assert "virtual_camera" not in json.loads(out.read_text())["checks"]


def test_camera_check_explains_missing_obs(tmp_path):
    """On a machine without OBS (like this Linux test box) the camera check fails clearly."""
    import mirrorcall.selfcheck as sc

    out = tmp_path / "r.json"
    assert sc.run(str(out), with_camera=True) == 1
    detail = json.loads(out.read_text())["checks"]["virtual_camera"]["detail"]
    assert "RuntimeError" in detail
