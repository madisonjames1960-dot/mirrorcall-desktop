"""Phase A test kit: it must run end to end and write a comparison video + report.
Uses the stub renderer here (no GPU, no model files); on the GPU server it uses LivePortrait."""
import json

import cv2
import numpy as np
import pytest

from mirrorcall.benchmark import driver_frames, sample_face


def test_phase_a_kit_runs(tmp_path):
    from cloudface import phase_a
    img = sample_face()
    photo = tmp_path / "me.jpg"
    cv2.imwrite(str(photo), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    clip = tmp_path / "talk.mp4"
    w = None
    for f in driver_frames(img, 16):
        b = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        if w is None:
            w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 20, (b.shape[1], b.shape[0]))
        w.write(b)
    w.release()
    out = tmp_path / "results"
    r = phase_a.run(str(photo), [str(clip)], str(out), renderer="stub", max_frames=16)
    c = r["clips"][0]
    assert c["frames"] == 16 and c["no_face_frames"] == 0
    assert c["liveportrait"]["mean_ms"] >= 0 and c["standard_cpu"]["mean_ms"] > 0
    assert (out / "talk_compare.mp4").stat().st_size > 10_000
    assert json.loads((out / "report.json").read_text())["clips"][0]["video"] == "talk_compare.mp4"
    txt = (out / "report.txt").read_text()
    assert "ANIMATION QUALITY" in txt and "PROCESSING PERFORMANCE" in txt
    live = r["clips"][0]["live"]
    assert live["liveportrait_smoothed"]["frames_shown"] > 0 and live["standard_cpu"]["frames_shown"] > 0


def test_motion_smoother_calms_noise_but_follows_moves():
    torch = pytest.importorskip("torch")
    from cloudface.renderers import MotionSmoother
    sm = MotionSmoother()
    rng = np.random.default_rng(0)

    def info(yaw):
        return {"pitch": torch.zeros(1, 1), "yaw": torch.tensor([[yaw]]), "roll": torch.zeros(1, 1),
                "exp": torch.zeros(1, 21, 3), "t": torch.zeros(1, 3), "scale": torch.ones(1, 1), "kp": None}
    still = [float(sm(info(rng.normal(0, 1.0)), i / 25)["yaw"]) for i in range(50)]
    assert np.std(still[10:]) < 0.5, "noise on a still head must be calmed"
    for i in range(50, 75):
        moved = float(sm(info(30.0), i / 25)["yaw"])
    assert moved > 25, "a real head turn must still come through"
