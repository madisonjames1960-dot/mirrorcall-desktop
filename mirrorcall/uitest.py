"""MirrorCall.exe --uitest result.json : the build machine walks through the real screens like a customer.

It needs MIRRORCALL_HOME set to an empty test folder, so it can never touch a customer's own key,
twins or settings. Steps (each must give the expected plain-words answer):
  licence  - the Activate screen shows a computer code and refuses a wrong key in plain words
  twins    - two twin photos; clicking the second one in Twin Studio makes Live Session use it
  xmax     - Full Look page: Xmax, X2.2 Flash, a made-up key, Save and test: the hidden browser opens and
             Xmax itself answers that the key is wrong (not "closed straight away"); no browser left after
  decart   - the same with Decart and a made-up key
  session  - Start session says plainly that Full Look is not ready (the tests did not pass)
  updates  - checking for updates answers without crashing
  worlds   - Twin Studio offers the 8 Virtual Worlds; picking one, and Blur my room, change the setting
  buy      - Buy minutes shows the packs; Buy on WhatsApp opens a chat with the pack and price filled in
  record   - Record a video makes a real MP4 file in Videos\\MirrorCall (FFmpeg works on this PC)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


def run(out: str | None) -> int:
    if not os.environ.get("MIRRORCALL_HOME"):
        print("--uitest needs MIRRORCALL_HOME set to an empty test folder (it never uses your own data).")
        return 2
    from PySide6.QtWidgets import QApplication
    from . import APP_NAME, __version__
    from .ui.widgets import apply_theme

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    apply_theme(app)
    res = {"version": __version__, "steps": {}}

    def step(name, ok, detail):
        res["steps"][name] = {"ok": bool(ok), "detail": str(detail)}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)

    def wait(cond, seconds):
        t = time.time() + seconds
        while time.time() < t:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.05)
        return False

    # licence screen
    try:
        from .ui.activate import ActivateDialog
        dlg = ActivateDialog("")
        dlg.show()
        dlg.key_edit.setPlainText("MCK1.not.a-real-key")
        dlg.activate_btn.click()
        app.processEvents()
        msg = dlg.msg_lbl.text()
        step("licence", len(dlg.code) >= 16 and "not valid" in msg, f"code shown; wrong key answer: {msg}")
        dlg.close()
    except Exception as e:
        step("licence", False, repr(e))

    from .samples import sample_face
    from . import tracking
    from .profiles import ConsentRecord
    from .ui.app import MainWindow
    from .ui.state import AppState
    st = AppState()
    w = MainWindow(st)
    w.show()
    app.processEvents()

    # twins
    try:
        img = sample_face()
        lm = tracking.detect_once(img)
        c = lambda n: ConsentRecord(n, "I agree", time.time(), True, "uitest")  # noqa: E731
        first = st.profiles.create("First Twin", img, lm, c("First Twin"))
        second = st.profiles.create("Second Twin", img[:, ::-1].copy(), lm, c("Second Twin"))
        st.set_active(first)
        w.changed()
        studio = w.studio
        row = next(i for i in range(studio.list.count()) if studio.list.item(i).data(0x0100) == second)
        studio.list.setCurrentRow(row)
        studio.list.itemClicked.emit(studio.list.item(row))
        w.live.tick()
        app.processEvents()
        step("twins", st.settings.active_profile == second and w.live.photo_lbl.text() == "Photo: Second Twin",
             f"clicked Second Twin; Live Session shows '{w.live.photo_lbl.text()}'")
    except Exception as e:
        step("twins", False, repr(e))

    # Full Look tests with made-up keys, through the real page and buttons
    from .engines import full_look
    page = w.upgrades
    w.nav.setCurrentRow(2)

    def full_look_test(plat, model, key, expect):
        page.platform_box.setCurrentIndex(page._platform_ids.index(plat))
        if model:
            i = page.model_box.findData(model)
            if i >= 0:
                page.model_box.setCurrentIndex(i)
        page.decart_edit.setText(key)
        t0 = time.time()
        page.decart_save.click()
        done = wait(lambda: page._full_testing is None and page.full_test_btn.isEnabled(), 150)
        text = page.full_lbl.text()
        return done and expect in text, f"{text} ({time.time() - t0:.0f} s)"

    try:
        ok, detail = full_look_test("xmax", "x2.2-flash", "xmax-made-up-key-0123456789", "did not accept this API key")
        from .engines.xmax import _procs_with, browser_log_file
        left = _procs_with("mirrorcall-xmax-")
        log_text = browser_log_file().read_text(encoding="utf-8") if browser_log_file().exists() else ""
        tried = [ln for ln in log_text.splitlines() if ln.startswith("Try:")]
        step("xmax", ok and not left, f"{detail}; browser: {' | '.join(tried) or 'no log'}; left running: {len(left)}")
        res["xmax_log"] = log_text
    except Exception as e:
        step("xmax", False, repr(e))

    try:
        ok, detail = full_look_test("decart", None, "decart-made-up-key-0123456789", "did not accept this API key")
        step("decart", ok, detail)
    except Exception as e:
        step("decart", False, repr(e))

    try:
        msg = st.start_session()
        step("session", msg is not None and msg.startswith("Full Look is not ready"), msg)
        st.stop_session()
    except Exception as e:
        step("session", False, repr(e))

    try:
        from . import updates
        try:
            info = updates.check()
            detail = f"newest is {info.version}" if info else f"no newer version than {updates.current_version()}"
        except updates.UpdateError as e:
            detail = f"answered: {e}"
        step("updates", True, detail)
    except Exception as e:
        step("updates", False, repr(e))

    try:
        page = w.studio
        n = page.world_list.count()
        page.bg_radio["world"].setChecked(True)
        if n > 1:
            page.world_list.setCurrentRow(1)
        app.processEvents()
        picked = st.settings.background_mode == "world" and st.background_config()[0] == "world"
        page.bg_radio["blur"].setChecked(True)
        app.processEvents()
        blur = st.settings.background_mode == "blur"
        page.bg_radio["room"].setChecked(True)
        step("worlds", n == 8 and picked and blur,
             f"{n} places: {', '.join(page.world_list.item(i).text() for i in range(n))}; picked "
             f"{st.settings.world_key}: {picked}; blur: {blur}")
    except Exception as e:
        step("worlds", False, repr(e))

    try:
        from . import account
        from .ui.buy import BuyDialog
        prices = account.parse_prices({"prices": {"currency": "NGN", "customRate": 2000, "packs": [
            {"name": "Starter", "minutes": 30, "bonus": 0, "price": 45000},
            {"name": "Pro", "minutes": 120, "bonus": 30, "price": 150000}]}, "contact": {}})
        d = BuyDialog(w, prices=prices)
        opened = []
        d.open_url, d.copy = opened.append, lambda t: None
        d.pack_rows[1].wa.click()
        d.close()
        step("buy", len(d.pack_rows) == 2 and opened and "Pro%20pack" in opened[0] and "150%2C000" in opened[0],
             opened[0] if opened else "nothing opened")
    except Exception as e:
        step("buy", False, repr(e))

    try:
        import numpy as np
        from .recorder import Recorder
        os.environ.setdefault("MIRRORCALL_VIDEOS", str(Path(os.environ["MIRRORCALL_HOME"]) / "videos"))
        rec = Recorder((1280, 720), 20, voice=False)
        rec.start()
        t0 = time.time()
        while time.time() - t0 < 2:
            rec.push(np.full((720, 1280, 3), int((time.time() - t0) * 100), np.uint8))
            time.sleep(0.05)
        path = rec.stop()
        size = path.stat().st_size if path else 0
        step("record", path is not None and size > 1000, f"{path} ({size} bytes)" if path else rec.error)
    except Exception as e:
        step("record", False, repr(e))

    full_look.set_platform("xmax")
    w.close()
    app.processEvents()
    res["ok"] = all(s["ok"] for s in res["steps"].values())
    if out:
        Path(out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if res["ok"] else 1
