"""The "Your fal.ai balance and usage" box on the Upgrades page.

Shows what is left on the person's fal.ai account, about how many minutes of Full Look that is,
what they spent in the last 30 days (per day and per model), and warns when the balance is low.
All reading happens in a background thread; keys are never shown.
"""
from __future__ import annotations

import datetime
import time
from typing import Callable, Optional, Tuple

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout

from .. import fal_account as fa
from ..engines import full_look
from .widgets import label

GOOD, WARN, BAD, MUTED = "#6EE7A8", "#FFC66D", "#FF7B7B", "#9aa3b2"
RECHECK_S = 120                 # opening the page re-reads the account if the last answer is older
MAX_DAYS_SHOWN = 7
MAX_MODELS_SHOWN = 5


def _c(text: str, color: str) -> str:
    return f"<span style='color:{color}'>{text}</span>"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def model_name(endpoint_id: str) -> str:
    for mid, name in full_look.PLATFORMS["fal"].models:
        if endpoint_id == mid or endpoint_id.startswith(mid + "/"):
            return f"Full Look ({name.split(' (')[0]})"
    return _esc(endpoint_id)


def _qty(q: float, unit: str) -> str:
    unit = _esc(unit or "units")
    if unit.lower() in ("second", "seconds", "s", "sec"):
        m, s = divmod(int(round(q)), 60)
        return f"{m} min {s} s" if m else f"{s} s"
    return f"{q:,.0f} {unit}" if q == int(q) else f"{q:,.2f} {unit}"


def _day(iso: str) -> str:
    try:
        return datetime.date.fromisoformat(iso).strftime("%d %b").lstrip("0")
    except ValueError:
        return _esc(iso)


KEY_HELP = ("Your Full Look key can run Full Look, but fal.ai doesn't let that kind of key read your balance. "
            "Make a second key that can only read: open <a href='{keys}'>fal.ai Keys</a>, click <b>Add key</b>, "
            "pick the <b>Billing</b> preset, then paste it below. That key can't run models or spend money.")


def describe(rep: Optional[fa.AccountReport], checking: bool, has_any_key: bool,
             has_billing_key: bool) -> Tuple[str, str, bool]:
    """(balance text, usage text, show the 'make a billing key' help). Plain words, HTML for a QLabel."""
    if not has_any_key:
        return ("Save your fal.ai key above to see your balance here.", "", False)
    if checking and rep is None:
        return ("Checking your fal.ai account...", "", False)
    if rep is None:
        return ("Click Refresh to check your fal.ai balance.", "", False)
    when = time.strftime("%H:%M", time.localtime(rep.checked_at))
    help_needed = False

    if rep.balance is not None:
        b = rep.balance
        mins = fa.full_look_minutes_left(b.amount)
        top = (f"<span style='font-size:15pt'><b>{fa.money(b.amount, b.currency)}</b></span> left on fal.ai"
               + (f" - about {mins} minute{'s' if mins != 1 else ''} of Full Look" if b.currency.upper() == "USD"
                  else ""))
        if rep.empty:
            top += "<br>" + _c("Your fal.ai balance is empty. Full Look won't run until you add credit.", BAD)
        elif rep.low:
            top += "<br>" + _c(f"Running low (under {fa.money(fa.LOW_BALANCE_USD)}). Add credit before a long "
                               "call: fal.ai stops Full Look when the balance runs out.", WARN)
        top += "<br>" + _c(f"Checked at {when}" + (" - refreshing..." if checking else ""), MUTED)
    else:
        e = rep.balance_error
        if e is not None and e.kind == "no_permission" and not has_billing_key:
            top = _c("Your balance can't be shown yet.", WARN)
            help_needed = True
        elif e is not None and e.kind == "wrong_key" and has_billing_key:
            top = _c("fal.ai did not accept your billing key. Paste a new one below, or remove it.", BAD)
        else:
            top = _c(str(e) if e else fa.MESSAGES["bad_reply"], WARN if e and e.kind in
                     ("network", "rate_limited", "server") else BAD)
        top += "<br>" + _c(f"Tried at {when}", MUTED)

    usage = ""
    u, ue = rep.usage, rep.usage_error
    if u is not None:
        if u.total <= 0:
            usage = f"Last {u.days} days: nothing spent."
        else:
            usage = f"Last {u.days} days: <b>{fa.money(u.total, u.currency)}</b> spent."
            if u.per_day:
                usage += "<br>Recent days: " + " &nbsp;·&nbsp; ".join(
                    f"{_day(d)} {fa.money(c, u.currency)}" for d, c in u.per_day[:MAX_DAYS_SHOWN])
            for line in [x for x in u.per_model if x.cost > 0 or x.quantity > 0][:MAX_MODELS_SHOWN]:
                usage += (f"<br>{model_name(line.model)}: {_qty(line.quantity, line.unit)} - "
                          f"{fa.money(line.cost, u.currency)}")
        usage += "<br>" + _c("These are fal.ai's own figures (days in UTC). Your full bill is on fal.ai.", MUTED)
    elif ue is not None and rep.balance is not None:
        if ue.kind == "no_permission":
            usage = _c("Spend history needs a key with the <b>Billing</b> preset (this one can only read the "
                       "balance).", WARN)
        else:
            usage = _c("Spend history: " + str(ue), WARN)
    return top, usage, help_needed


class FalAccountBox(QGroupBox):
    def __init__(self, open_url: Callable[[str], None]):
        super().__init__("Your fal.ai balance and usage")
        self.open_url = open_url
        self._job: Optional[fa.BackgroundCheck] = None
        lay = QVBoxLayout(self)
        self.balance_lbl = label("")
        self.balance_lbl.setOpenExternalLinks(True)
        self.usage_lbl = label("")
        self.help_lbl = label(KEY_HELP.format(keys=fa.KEYS_PAGE), "muted")
        self.help_lbl.setOpenExternalLinks(True)
        lay.addWidget(self.balance_lbl)
        lay.addWidget(self.usage_lbl)
        lay.addWidget(self.help_lbl)

        krow = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_save = QPushButton("Save billing key")
        self.key_save.clicked.connect(self.save_billing_key)
        self.key_forget = QPushButton("Remove billing key")
        self.key_forget.clicked.connect(self.forget_billing_key)
        krow.addWidget(self.key_edit, 1)
        krow.addWidget(self.key_save)
        krow.addWidget(self.key_forget)
        lay.addLayout(krow)
        self.key_msg = label("", "muted")
        lay.addWidget(self.key_msg)

        arow = QHBoxLayout()
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.check_now)
        self.credit_btn = QPushButton("Add credit on fal.ai")
        self.credit_btn.clicked.connect(lambda: self.open_url(fa.BILLING_PAGE))
        arow.addWidget(self.refresh_btn)
        arow.addWidget(self.credit_btn)
        arow.addStretch()
        lay.addLayout(arow)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.update_view()

    # ----- keys -----
    @staticmethod
    def _keys() -> Tuple[Optional[str], Optional[str]]:
        return full_look.load_key(platform="fal"), fa.load_billing_key()

    def save_billing_key(self) -> None:
        try:
            fa.save_billing_key(self.key_edit.text())
        except ValueError as e:
            self.key_msg.setText(_c(str(e), WARN))
            return
        except Exception:
            self.key_msg.setText(_c("Could not save the key on this computer.", BAD))
            return
        self.key_edit.clear()
        self.key_msg.setText("Billing key saved on this computer (encrypted).")
        fa.forget_report()
        self.check_now()

    def forget_billing_key(self) -> None:
        fa.forget_billing_key()
        fa.forget_report()
        self.key_msg.setText("Billing key removed.")
        self.check_now()

    # ----- reading the account -----
    def check_now(self) -> None:
        if self._job is not None:
            return
        flk, bk = self._keys()
        if not (flk or bk):
            self.update_view()
            return
        self._job = fa.BackgroundCheck(flk, bk)
        self.refresh_btn.setEnabled(False)
        self.update_view()
        self.timer.start(200)

    def check_if_old(self) -> None:
        rep = fa.last_report
        if rep is None or time.time() - rep.checked_at > RECHECK_S or rep.usage is None:
            self.check_now()
        else:
            self.update_view()

    def key_changed(self) -> None:
        """The Full Look key was saved or removed: the old answer may be for another account."""
        fa.forget_report()
        self.check_now()

    def _poll(self) -> None:
        if self._job is None or not self._job.done:
            return
        self.timer.stop()
        self._job = None
        self.refresh_btn.setEnabled(True)
        self.update_view()

    def update_view(self) -> None:
        flk, bk = self._keys()
        top, usage, help_needed = describe(fa.last_report, self._job is not None, bool(flk or bk), bk is not None)
        self.balance_lbl.setText(top)
        self.usage_lbl.setText(usage)
        self.usage_lbl.setVisible(bool(usage))
        self.help_lbl.setVisible(help_needed)
        self.key_forget.setVisible(bk is not None)
        self.key_edit.setPlaceholderText("Billing key saved - paste a new one to replace it" if bk
                                         else "Paste a fal.ai Billing key (optional, read-only)")
        self.refresh_btn.setVisible(bool(flk or bk))
