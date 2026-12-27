"""Buy minutes: the owner's packs and prices from mirrorcall.site, bought by messaging the owner.

Exactly like the website: nothing is paid in MirrorCall or on the website. "Buy on WhatsApp" opens a chat
with the owner with the message filled in (pack, price and your account email). "Buy on Telegram" copies
the same message and opens the owner's Telegram chat, to paste it there. The owner adds the minutes once
you've paid him. Anyone who wants to test first can ask for 2 free test minutes the same way.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QDialog, QFrame, QGridLayout, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout,
                               QWidget)

from .. import account
from .widgets import label


class BuyRow(QWidget):
    """Buy on WhatsApp + Buy on Telegram, for one message."""

    def __init__(self, dlg: "BuyDialog", message: str, verb: str = "Buy"):
        super().__init__()
        self.dlg, self.message = dlg, message
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.wa = QPushButton(f"{verb} on WhatsApp")
        self.wa.setMinimumHeight(34)
        self.wa.setObjectName("primary")
        self.wa.clicked.connect(lambda: self.dlg.open_url(account.whatsapp_url(self.dlg.prices.whatsapp, self.message)))
        self.tg = QPushButton(f"{verb} on Telegram")
        self.tg.setMinimumHeight(34)
        self.tg.clicked.connect(self.telegram)
        h.addWidget(self.wa)
        h.addWidget(self.tg)
        h.addStretch()

    def telegram(self):
        self.dlg.copy(self.message)
        self.dlg.hint.setText("Your message is copied. Paste it in the Telegram chat.")
        self.dlg.open_url(account.telegram_url(self.dlg.prices.telegram))


class BuyDialog(QDialog):
    def __init__(self, parent=None, prices: account.Prices = None):
        super().__init__(parent)
        self.setWindowTitle("Buy minutes")
        self.setMinimumWidth(600)
        self.resize(640, 760)
        self.open_url = lambda url: QDesktopServices.openUrl(QUrl(url))      # replaceable in tests
        self.copy = lambda text: QGuiApplication.clipboard().setText(text)
        u = account.cached_user()
        self.email = u.email if u else ""
        self.prices = prices
        self._error = ""
        v = QVBoxLayout(self)
        v.addWidget(label("Buy minutes", "h1"))
        left = f"You have <b>{account.minutes_text(u.balance_seconds)}</b> left (when last checked). " if u else ""
        v.addWidget(label(left + "Pick a pack and message the owner. Once you've paid, the owner adds the minutes "
                          "to your account, and they show here and on mirrorcall.site.", "muted"))
        from PySide6.QtWidgets import QScrollArea
        box = QWidget()
        box.setObjectName("page")
        self.body = QVBoxLayout(box)
        self.body.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        from PySide6.QtCore import Qt
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(box)
        scroll.setMinimumHeight(420)
        v.addWidget(scroll, 1)
        self.hint = label("", "good")
        v.addWidget(self.hint)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(close)
        v.addLayout(row)
        if prices is None:
            self.wait = label("Loading the prices...", "muted")
            self.body.addWidget(self.wait)
            threading.Thread(target=self._load, daemon=True).start()
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._loaded)
            self._timer.start(100)
        else:
            self._build()

    def _load(self):
        try:
            self.prices = account.load_prices()
        except account.AccountError as e:
            self._error = str(e)

    def _loaded(self):
        if self.prices is None and not self._error:
            return
        self._timer.stop()
        self.wait.hide()
        if self._error:
            self.body.addWidget(label(self._error, "bad"))
            self.prices = account.Prices("NGN", [], 0, "", account.DEFAULT_CONTACT["whatsapp"],
                                         account.DEFAULT_CONTACT["telegram"])
            self.body.addWidget(label("You can still message the owner:", "muted"))
            self.body.addWidget(BuyRow(self, "Hello, I'd like to buy minutes for MirrorCall."
                                       + (f" My MirrorCall account email is {self.email}." if self.email else ""),
                                       "Message"))
            return
        self._build()

    @staticmethod
    def _card() -> tuple:
        f = QFrame()
        f.setObjectName("card")
        lay = QVBoxLayout(f)
        lay.setContentsMargins(14, 12, 14, 12)
        return f, lay

    def _build(self):
        p = self.prices
        grid = QGridLayout()
        grid.setSpacing(10)
        per = lambda k: k.price / max(1, k.minutes + k.bonus)
        best = min(p.packs, key=per) if len(p.packs) > 1 else None
        self.pack_rows = []
        for i, k in enumerate(p.packs):
            f, lay = self._card()
            lay.addWidget(label(k.name + ("  ·  Best value" if k is best else ""), "h2"))
            lay.addWidget(label(f"<b>{account.price_text(k.price, p.currency)}</b>", "h1"))
            lay.addWidget(label(k.minutes_label, "muted"))
            r = BuyRow(self, account.buy_message(k, p.currency, self.email))
            self.pack_rows.append(r)
            lay.addWidget(r)
            grid.addWidget(f, i // 2, i % 2)
        self.body.addLayout(grid)
        if p.note:
            self.body.addWidget(label(p.note, "muted"))
        # any number of minutes below the smallest pack, at the owner's price per minute
        self.custom_row = None
        if p.packs and p.custom_rate > 0:
            smallest = min(k.minutes for k in p.packs)
            top = max(1, smallest - 1)
            f, lay = self._card()
            lay.addWidget(label("Custom minutes", "h2"))
            lay.addWidget(label(f"Need fewer than {smallest} minutes? Pick any amount from 1 to {top} at "
                                f"{account.price_text(p.custom_rate, p.currency)} a minute.", "muted"))
            line = QHBoxLayout()
            self.custom = QSpinBox()
            self.custom.setRange(1, top)
            self.custom.setValue(min(10, top))
            self.custom_total = label("")
            line.addWidget(label("Minutes"))
            line.addWidget(self.custom)
            line.addWidget(self.custom_total, 1)
            lay.addLayout(line)
            self.custom_row = BuyRow(self, "")
            lay.addWidget(self.custom_row)
            self.custom.valueChanged.connect(self._custom_changed)
            self._custom_changed(self.custom.value())
            self.body.addWidget(f)
        # test before buying: the owner adds 2 free minutes by hand, so he knows who is trying it
        f, lay = self._card()
        lay.addWidget(label("Want to try it first? 2 free test minutes", "h2"))
        lay.addWidget(label("Message the owner on WhatsApp or Telegram. Once your account is approved, the owner "
                            "adds 2 free minutes so you can test it before you buy.", "muted"))
        self.trial_row = BuyRow(self, account.trial_message(self.email), "Ask")
        lay.addWidget(self.trial_row)
        self.body.addWidget(f)

    def _custom_changed(self, n: int):
        p = self.prices
        self.custom_total.setText(f"= {account.price_text(n * p.custom_rate, p.currency)}")
        self.custom_row.message = account.custom_message(n, p, self.email)
