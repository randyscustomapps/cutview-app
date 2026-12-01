"""Start screen: the fields he can open (the ones that come with Cutview, then the ones he opened before).
Big rows for a touchpad / touchscreen: tap a row then Open, or double-click / double-tap it."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import source as S

START_STYLE = """
#start { background: #f6f6f4; }
#starttitle { font-size: 26px; font-weight: bold; color: #222; }
#startsub { font-size: 14px; color: #555; }
#starthead { font-size: 16px; font-weight: bold; color: #222; margin-top: 14px; }
#fieldrow { background: white; border: 1px solid #d4d4d0; border-radius: 8px; }
#fieldrow[sel="true"] { background: #e7effb; border: 2px solid #1f5fbf; }
#fieldname { font-size: 17px; font-weight: bold; color: #222; }
#fieldinfo { font-size: 12px; color: #666; }
#fieldgone { font-size: 12px; color: #b03a2e; }
#rmrecent { background: white; color: #555; border: 1px solid #ccc; border-radius: 6px; font-size: 18px; }
#rmrecent:hover { background: #fbe3e0; color: #b03a2e; }
#emptyhint { font-size: 13px; color: #777; }
#bigbtn { font-size: 15px; padding: 10px 22px; border-radius: 6px; border: 1px solid #999; background: white;
          color: #222; }
#bigopen { font-size: 15px; font-weight: bold; padding: 10px 28px; border-radius: 6px; background: #1f5fbf;
           color: white; }
#bigopen:disabled { background: #9db5d8; }
"""


def describe(src: S.FieldSource):
    """(info line, missing-files line or None) for a row."""
    gone = src.missing()
    if gone and gone[0][0] == "dtm":
        return os.path.dirname(src.dtm), f"Elevation file not found: {os.path.basename(src.dtm)}"
    bits = ["Ortho photo" if src.ortho else "No ortho photo"]
    if src.builtin:
        bits.append("plan ditches")
    if src.boundary:
        bits.append("boundary")
    if src.drain:
        bits.append("existing drain")
    info = " · ".join(bits) + "   —   " + os.path.dirname(src.dtm)
    note = ("Not found: " + ", ".join(os.path.basename(S.split_layer(v)[0]) for _k, v in gone)) if gone else None
    return info, note


class FieldRow(QtWidgets.QFrame):
    def __init__(self, screen, src: S.FieldSource, recent: bool):
        super().__init__()
        self.screen_, self.src, self.recent = screen, src, recent
        self.setObjectName("fieldrow")
        self.setMinimumHeight(72)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_AcceptTouchEvents, False)    # taps arrive as clicks
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(16, 8, 10, 8)
        v = QtWidgets.QVBoxLayout()
        v.setSpacing(2)
        name = QtWidgets.QLabel(src.name)
        name.setObjectName("fieldname")
        info, gone = describe(src)
        self.info = QtWidgets.QLabel(info)
        self.info.setObjectName("fieldinfo")
        self.info.setToolTip(src.dtm)
        self.info.setMinimumWidth(10)
        v.addWidget(name)
        v.addWidget(self.info)
        self.gone = gone is not None and not os.path.exists(src.dtm)
        if gone:
            g = QtWidgets.QLabel(gone)
            g.setObjectName("fieldgone")
            v.addWidget(g)
        h.addLayout(v, 1)
        self.rm = None
        if recent:
            self.rm = QtWidgets.QToolButton()
            self.rm.setObjectName("rmrecent")
            self.rm.setText("✕")
            self.rm.setToolTip(f"Take {src.name} off this list (its files are not touched)")
            self.rm.setFixedSize(44, 44)
            self.rm.clicked.connect(lambda: screen.remove(src))
            h.addWidget(self.rm, 0, Qt.AlignVCenter)
        self.set_sel(False)

    def set_sel(self, on):
        self.setProperty("sel", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.screen_.choose(self)
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.screen_.choose(self)
            self.screen_.open_selected()


class StartScreen(QtWidgets.QWidget):
    def __init__(self, data_dir=None):
        super().__init__()
        self.data_dir = data_dir or S.DATA
        self.setObjectName("start")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowTitle("Cutview (preview)")
        self.setStyleSheet(START_STYLE)
        self.rows = []
        self.sel = None
        self.opened = None
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(36, 28, 36, 20)
        t = QtWidgets.QLabel("Cutview")
        t.setObjectName("starttitle")
        s = QtWidgets.QLabel("Pick a field.")
        s.setObjectName("startsub")
        outer.addWidget(t)
        outer.addWidget(s)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        QtWidgets.QScroller.grabGesture(self.scroll.viewport(), QtWidgets.QScroller.TouchGesture)
        outer.addWidget(self.scroll, 1)
        bar = QtWidgets.QHBoxLayout()
        self.pick_btn = QtWidgets.QPushButton("Open field…")
        self.pick_btn.setObjectName("bigbtn")
        self.pick_btn.setToolTip("Pick an elevation file (DTM .tif). The ortho photo next to it is found by itself.")
        self.pick_btn.clicked.connect(self.pick_dtm)
        self.open_btn = QtWidgets.QPushButton("Open")
        self.open_btn.setObjectName("bigopen")
        self.open_btn.clicked.connect(self.open_selected)
        bar.addWidget(self.pick_btn)
        bar.addStretch(1)
        bar.addWidget(self.open_btn)
        outer.addLayout(bar)
        for key, fn in (("Return", self.open_selected), ("Enter", self.open_selected),
                        ("Up", lambda: self.step(-1)), ("Down", lambda: self.step(1))):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=fn)
        self.refresh()

    # ------------------------------------------------------------------ list
    def refresh(self):
        keep = self.sel.src if self.sel else None
        self.rows, self.sel = [], None
        body = QtWidgets.QWidget()
        body.setObjectName("start")
        body.setAttribute(Qt.WA_StyledBackground, True)
        v = QtWidgets.QVBoxLayout(body)
        v.setContentsMargins(0, 0, 8, 0)
        v.setSpacing(8)
        self.bundled = S.bundled_fields(self.data_dir)
        self.recent = S.load_recent()
        for head, lst, rec, empty in (("Fields", self.bundled, False, "No fields came with Cutview."),
                                      ("Recent fields", self.recent, True,
                                       "Fields you open with “Open field…” show up here.")):
            h = QtWidgets.QLabel(head)
            h.setObjectName("starthead")
            v.addWidget(h)
            if not lst:
                e = QtWidgets.QLabel(empty)
                e.setObjectName("emptyhint")
                v.addWidget(e)
            for src in lst:
                r = FieldRow(self, src, rec)
                self.rows.append(r)
                v.addWidget(r)
        v.addStretch(1)
        self.scroll.setWidget(body)
        pick = next((r for r in self.rows if keep is not None and S._same(r.src, keep)), None)
        pick = pick or next((r for r in self.rows if not r.gone), None)
        self.choose(pick)

    def choose(self, row):
        if self.sel is not None and self.sel in self.rows:
            self.sel.set_sel(False)
        self.sel = row
        if row is not None:
            row.set_sel(True)
            self.scroll.ensureWidgetVisible(row)
        self.open_btn.setEnabled(row is not None and not row.gone)

    def step(self, k):
        if not self.rows:
            return
        i = self.rows.index(self.sel) if self.sel in self.rows else -1
        self.choose(self.rows[max(0, min(len(self.rows) - 1, i + k))])

    def remove(self, src):
        S.remove_recent(src)
        self.refresh()

    # ------------------------------------------------------------------ open
    def open_selected(self):
        if self.sel is None or self.sel.gone:
            return
        self.open_source(self.sel.src)

    def open_source(self, src):
        from .app import open_field_window
        self.opened = open_field_window(src, self)
        if self.opened is None:
            self.refresh()
        return self.opened

    def pick_dtm(self):
        from .app import OpenFieldDialog
        start = os.path.dirname(self.recent[0].dtm) if self.recent else os.path.expanduser("~")
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Pick the elevation file (DTM)", start,
                                                     "GeoTIFF (*.tif *.tiff);;All files (*)")
        if not p:
            return
        dlg = OpenFieldDialog(self, None)
        dlg.show_found(S.source_for_dtm(p))
        if dlg.exec() and dlg.result_source is not None:
            self.open_source(dlg.result_source)


def show_start(data_dir=None):
    from .app import _WINDOWS, fit_to_screen
    w = StartScreen(data_dir)
    fit_to_screen(w, 1100, 760)
    _WINDOWS.append(w)
    w.show()
    w.raise_()
    w.activateWindow()
    return w
