"""Cutview - field drainage designer (Field 1 by default, or any field opened from the Menu).

Layout: big 3D map with one Menu button; short panel on the right (layers, puddles,
ditch); 2D profile along the bottom (on/off in the Menu).
Moving the map: touchpad two fingers turn / tilt, pinch (or Ctrl+scroll) zooms, one finger pans; mouse right- or
middle-drag rotates, left-drag pans, wheel zooms (toward the pointer); arrows / + - keys. Left click selects / adds points.
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings

import numpy as np

os.environ.setdefault("QT_API", "pyside6")
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

import pyvista as pv  # noqa: E402
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTerrain  # noqa: E402
from pyvistaqt import QtInteractor  # noqa: E402

import matplotlib.ticker  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from . import ditch as D  # noqa: E402
from .field import Field, Ditch, ELEV_SCALES, BOT_RGB, TOP_RGB, HERE, WEST, PLAN_TOTAL_FT, PLAN_TOTAL_YD3  # noqa: E402
from . import source as S  # noqa: E402
from .suggest import suggest_ditches  # noqa: E402
from .terrain import Terrain  # noqa: E402
from .export_hook import EXPORT_AVAILABLE  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)

USER_FILE = os.path.join(HERE, "my_ditches", "my_ditches.json")
LIFT = 0.12            # m, brown lines sit just above the draped surface
DRAIN_RGB = (0.86, 0.86, 0.84)   # existing drain: thin faint grey dashes, never puddle blue or a cut brown
PATH_RGB = (0.12, 0.45, 0.95)

# key, label, default on, default opacity (%)
LAYERS = [
    ("ortho", "Ortho photo", True, 100),
    ("elev", "Elevation colour", False, 60),
    ("hillshade", "Hillshade", False, 55),
    ("cut", "Cut", True, 100),
    ("boundary", "Field boundary", True, 100),
    ("puddles", "Puddles", True, 75),
    ("dropped", "Dropped old lines", False, 100),
    ("shape", "Shape correction", False, 60),
    ("west", "Existing drain", False, 70),
]
RASTER_KEYS = {"ortho", "elev", "hillshade", "puddles", "shape"}


def layer_rows(field):
    """The layer list for this field. Only layers the field really has: no west drain, plan extras or shape
    correction on another field unless that data is there. The drain layer is named from its file."""
    out = []
    for k, label, on, op in LAYERS:
        if k == "ortho" and not field.has_ortho:
            continue
        if k == "elev" and not field.has_ortho:
            on, op = True, 70
        if k == "west":
            if not field.vec.get("west"):
                continue
            label = field.drain_label or "Existing drain"
        if k == "boundary" and not field.vec.get("boundary"):
            continue
        if k in ("dropped", "shape") and not field.is_field1:
            continue
        out.append((k, label, on, op))
    return out
JOIN_RGB = (0.98, 0.85, 0.15)


def fmt_ft(v, d=2):
    return f"{v:,.{d}f} ft"


def polylines_pd(polys):
    polys = [np.asarray(p, "f8") for p in polys if len(p) >= 2]
    if not polys:
        return None
    pts = np.vstack(polys)
    cells = []
    off = 0
    for p in polys:
        n = len(p)
        cells.append(np.r_[n, off + np.arange(n)])
        off += n
    pd = pv.PolyData(pts)
    pd.lines = np.concatenate(cells).astype(np.int64)
    return pd


def dashify(coords, on=6.0, off=4.0):
    """Split a polyline into dash pieces (metres)."""
    c = np.asarray(coords, "f8")
    if len(c) < 2:
        return []
    s = D.polyline_s(c)
    out = []
    a = 0.0
    while a < s[-1]:
        b = min(a + on, s[-1])
        ss = np.r_[a, s[(s > a) & (s < b)], b]
        out.append(np.c_[np.interp(ss, s, c[:, 0]), np.interp(ss, s, c[:, 1])])
        a = b + off
    return out


# ====================================================================== mouse
class MapStyle(vtkInteractorStyleTerrain):
    """Middle-drag, right-drag or Ctrl+left-drag rotates, left-drag pans, wheel (or two-finger scroll) zooms.
    A left or right click with no drag goes to the app."""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.press = None
        self.dragging_vertex = None
        self.line_grab = None        # pressed on the picked ditch's line: drag it once the mouse moves
        self.line_dragging = False
        self.rpress = None           # right button down: a click unless it moves, then it rotates
        self.rrot = False
        self.ctrl_rot = False
        self.AddObserver("LeftButtonPressEvent", self.left_down)
        self.AddObserver("LeftButtonReleaseEvent", self.left_up)
        self.AddObserver("MiddleButtonPressEvent", self.mid_down)
        self.AddObserver("MiddleButtonReleaseEvent", self.mid_up)
        self.AddObserver("RightButtonPressEvent", self.right_down)
        self.AddObserver("RightButtonReleaseEvent", self.right_up)
        self.AddObserver("MouseMoveEvent", self.move)
        self.AddObserver("MouseWheelForwardEvent", lambda *a: self.app.zoom_at(*self.pos(), 1))
        self.AddObserver("MouseWheelBackwardEvent", lambda *a: self.app.zoom_at(*self.pos(), -1))
        self.AddObserver("CharEvent", lambda *a: None)          # no VTK single-key shortcuts
        self.AddObserver("KeyPressEvent", lambda *a: None)

    def pos(self):
        return self.GetInteractor().GetEventPosition()

    def left_down(self, *_):
        x, y = self.pos()
        if self.GetInteractor().GetControlKey():
            self.ctrl_rot = True
            self.mid_down()
            return
        self.press = (x, y, time.time())
        v = self.app.vertex_hit(x, y)
        if v is not None:
            self.dragging_vertex = v
            return
        g = self.app.line_hit(x, y)
        if g is not None:
            self.line_grab = g
            self.line_dragging = False
            return
        self.app.tip.hide()
        self.FindPokedRenderer(x, y)
        self.StartPan()

    def left_up(self, *_):
        x, y = self.pos()
        if self.ctrl_rot:
            self.ctrl_rot = False
            self.EndRotate()
            return
        if self.dragging_vertex is not None:
            held = self.press is not None and abs(x - self.press[0]) + abs(y - self.press[1]) <= 5
            if held and time.time() - self.press[2] >= 0.6:
                self.app.remove_vertex(self.dragging_vertex)     # press and hold a dot: take it out
            elif not held:
                self.app.vertex_drop(self.dragging_vertex, x, y)
            self.dragging_vertex = None
            self.press = None
            return
        if self.line_grab is not None:
            if self.line_dragging:
                self.app.line_drag_drop(x, y)
            else:
                self.app.map_click(x, y)          # a click on the line (edit mode: adds a dot)
            self.line_grab = None
            self.line_dragging = False
            self.press = None
            return
        self.EndPan()
        if self.press and abs(x - self.press[0]) + abs(y - self.press[1]) <= 5:
            self.app.map_click(x, y)
        self.press = None

    def mid_down(self, *_):
        self.app.tip.hide()
        self.app.to_perspective()
        x, y = self.pos()
        self.FindPokedRenderer(x, y)
        self.StartRotate()

    def mid_up(self, *_):
        self.EndRotate()

    def right_down(self, *_):
        self.rpress = self.pos()
        self.rrot = False

    def right_up(self, *_):
        if self.rrot:
            self.EndRotate()
        elif self.rpress is not None:
            self.app.map_right_click(*self.rpress)
        self.rpress = None
        self.rrot = False

    def move(self, *_):
        x, y = self.pos()
        if self.rpress is not None and not self.rrot and abs(x - self.rpress[0]) + abs(y - self.rpress[1]) > 4:
            self.rrot = True
            self.mid_down()
        if self.dragging_vertex is not None:
            self.app.vertex_drag(self.dragging_vertex, x, y)
            return
        if self.line_grab is not None:
            if not self.line_dragging and self.press and abs(x - self.press[0]) + abs(y - self.press[1]) > 4:
                self.line_dragging = True
                self.app.line_drag_start(self.line_grab)
            if self.line_dragging:
                self.app.line_drag_move(x, y)
            return
        self.OnMouseMove()
        if self.GetState() == 0:      # not rotating / panning
            self.app.hover_request(x, y)


# ====================================================================== profile
class Profile(QtWidgets.QFrame):
    hovered = QtCore.Signal(float)     # station (m) under the mouse, or -1 when leaving

    def __init__(self):
        super().__init__()
        self.setObjectName("profile")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 2)
        self.head = QtWidgets.QLabel("2D profile")
        self.head.setObjectName("profhead")
        lay.addWidget(self.head)
        self.fig = Figure(figsize=(12, 2.2), dpi=96, facecolor="#f7f5f0")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(170)
        lay.addWidget(self.canvas)
        self.ax = self.fig.add_axes([0.055, 0.22, 0.935, 0.72])
        self.d = None
        self.mark = []
        self.drain_name = "west drain"
        self.height_note = "ellipsoid ft"
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("draw_event", self._grab_bg)
        self._bg = None
        self.canvas.mpl_connect("axes_leave_event", lambda e: self.hovered.emit(-1.0))
        self.show_ditch(None)

    def show_ditch(self, d):
        self.d = d
        ax = self.ax
        ax.clear()
        self.mark = []
        self._bg = None
        ax.set_facecolor("#fbfaf7")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#999")
        ax.tick_params(colors="#444", labelsize=9)
        ax.grid(True, color="#e3e0da", lw=0.8)
        if d is None:
            self.head.setText("<b>2D profile</b> &nbsp;&nbsp; click a ditch on the map")
            ax.set_xticks([])
            ax.set_yticks([])
            self.canvas.draw_idle()
            return
        s = d.s * D.M2FT
        g = d.zg * D.M2FT
        b = d.inv * D.M2FT
        ax.fill_between(s, g, b, where=g > b, color="#d9c3a2", lw=0, label="Dirt to cut", interpolate=True)
        ax.plot(s, g, color="#2f3b2a", lw=1.4, label="Ground")
        ax.plot(s, b, color="#5a3210", lw=2.0, label="Ditch bottom")
        if np.any(d.too_deep):
            ax.plot(np.where(d.too_deep, s, np.nan), np.where(d.too_deep, b, np.nan), color="#c0392b", lw=3,
                    label="Deeper than max depth")
        sh = getattr(d, "too_shallow", None)
        if sh is not None and np.any(sh):
            ax.plot(np.where(sh, s, np.nan), np.where(sh, b, np.nan), color="#e67e22", lw=3,
                    label="Shallower than min depth")
        j = getattr(d, "join", None)
        if j is not None:
            who = self.drain_name if j["name"] == WEST else j["name"]
            jb = j["bottom_z"] * D.M2FT
            ax.plot([s[-1]], [jb], "o", ms=9, mfc="#f4d03f", mec="#5a3210", mew=1.5, zorder=5,
                    label=f"Meets {who} bottom")
            ax.annotate(f"{who} bottom\n{jb:,.2f} ft", (s[-1], jb), xytext=(-8, -4), textcoords="offset points",
                        ha="right", va="top", fontsize=8.5, color="#5a3210")
        ax.set_xlim(0, max(s[-1], 1))
        lo, hi = np.nanmin(b), np.nanmax(g)
        pad = max((hi - lo) * 0.12, 0.2)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.1f}"))
        ax.set_xlabel(f"Distance along {d.name} (ft)", fontsize=9, color="#333")
        ax.set_ylabel("Elevation (ft)", fontsize=9, color="#333")
        ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9, ncol=4, edgecolor="#ccc")
        self.head.setText(f"<b>2D profile</b> &nbsp;&nbsp; <b>{d.name}</b> &nbsp;·&nbsp; ground vs ditch bottom "
                          f"&nbsp;·&nbsp; <span style='color:#666'>{self.height_note}</span>")
        self.canvas.draw_idle()

    def _grab_bg(self, _e=None):
        """After a full draw, keep the picture without the mark so the mark can move by blitting."""
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        for m in self.mark:
            self.ax.draw_artist(m)

    def set_mark(self, k):
        for m in self.mark:
            try:
                m.remove()
            except Exception:  # noqa: BLE001
                pass
        self.mark = []
        d = self.d
        if d is not None and k is not None and 0 <= k < len(d.s):
            s = d.s[k] * D.M2FT
            g, b = d.zg[k] * D.M2FT, d.inv[k] * D.M2FT
            ax = self.ax
            self.mark.append(ax.axvline(s, color="#1f5fbf", lw=1.6))
            self.mark.append(ax.plot([s, s], [g, b], "o", color="#1f5fbf", ms=5)[0])
            x0, x1 = ax.get_xlim()
            right = s < x0 + 0.75 * (x1 - x0)
            txt = (f"{s:,.0f} ft along {d.name}\nCut  {max(g - b, 0):.2f} ft\n"
                   f"Ground  {g:,.2f} ft\nBottom  {b:,.2f} ft")
            self.mark.append(ax.annotate(txt, (s, (g + b) / 2), xytext=(12 if right else -12, 0),
                                         textcoords="offset points", ha="left" if right else "right", va="center",
                                         fontsize=8.5, color="#123",
                                         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1f5fbf", lw=1)))
        for m in self.mark:
            m.set_animated(True)
        if self._bg is None or not self.isVisible():
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._bg)
        for m in self.mark:
            self.ax.draw_artist(m)
        self.canvas.blit(self.fig.bbox)

    def _motion(self, e):
        if self.d is None or e.inaxes is not self.ax or e.xdata is None:
            return
        self.hovered.emit(float(e.xdata) * D.FT2M)


# ====================================================================== menu popup
class MenuPopup(QtWidgets.QFrame):
    def __init__(self, win):
        super().__init__(win, Qt.Popup)
        self.win = win
        self.setObjectName("menupop")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(4)
        t = QtWidgets.QLabel("<b>Menu</b>")
        lay.addWidget(t)

        self.new_btn = QtWidgets.QPushButton("Start new ditch\nClick points on the field, then Save")
        self.new_btn.setObjectName("bigitem")
        self.new_btn.clicked.connect(lambda: (self.hide(), win.start_new_ditch()))
        lay.addWidget(self.new_btn)
        self.suggest_btn = QtWidgets.QPushButton("Suggest ditch\nLeast dirt to drain the puddles shown")
        self.suggest_btn.setObjectName("bigitem")
        self.suggest_btn.clicked.connect(lambda: (self.hide(), win.run_suggest()))
        lay.addWidget(self.suggest_btn)

        def row(title, widget, sub=None):
            w = QtWidgets.QWidget()
            g = QtWidgets.QGridLayout(w)
            g.setContentsMargins(6, 6, 6, 6)
            g.addWidget(QtWidgets.QLabel(f"<b>{title}</b>"), 0, 0)
            g.addWidget(widget, 0, 1, alignment=Qt.AlignRight)
            if sub:
                lab = QtWidgets.QLabel(sub)
                lab.setObjectName("sub")
                g.addWidget(lab, 1, 0, 1, 2)
            w.setObjectName("menurow")
            lay.addWidget(w)
            return w

        self.hover = QtWidgets.QCheckBox("ON")
        self.hover.toggled.connect(lambda v: (self.hover.setText("ON" if v else "OFF"), win.set_hover(v)))
        row("Hover height", self.hover, "Mouse shows feet from the map")
        self.prof = QtWidgets.QCheckBox("ON")
        self.prof.toggled.connect(lambda v: (self.prof.setText("ON" if v else "OFF"), win.set_profile_visible(v)))
        row("2D profile", self.prof, "Along the bottom. The mark follows both ways")
        vw = QtWidgets.QWidget()
        vl = QtWidgets.QHBoxLayout(vw)
        vl.setContentsMargins(0, 0, 0, 0)
        self.ve = QtWidgets.QSlider(Qt.Horizontal)
        self.ve.setRange(2, 20)          # half steps: 1.0x .. 10x
        self.ve.setValue(2)
        self.ve.setFixedWidth(150)
        self.ve_lab = QtWidgets.QLabel("1.0×")
        self.ve_lab.setMinimumWidth(40)
        self.ve.valueChanged.connect(lambda v: (self.ve_lab.setText(f"{v / 2:.1f}×"), win.set_ve(v / 2)))
        vl.addWidget(self.ve)
        vl.addWidget(self.ve_lab)
        row("Vertical", vw, "1.0× is true scale")
        self.scraper = QtWidgets.QDoubleSpinBox()
        self.scraper.setRange(2.0, 30.0)
        self.scraper.setSingleStep(0.5)
        self.scraper.setDecimals(1)
        self.scraper.setSuffix(" ft")
        self.scraper.setValue(win.field.scraper_ft)
        self.scraper.setKeyboardTracking(False)
        self.scraper.valueChanged.connect(win.set_scraper)
        row("Scraper width", self.scraper)
        row("Moving the map", QtWidgets.QLabel(""),
            "Mouse: Left-drag moves the map.\n"
            "Right-drag or middle-drag turns and tilts.\n"
            "Wheel zooms toward the pointer.\n"
            "Touchpad: two fingers turn and tilt. Pinch zooms.\n"
            "Keys: arrows turn and tilt, + and − zoom.\n"
            "Compass (bottom right): red N, blue arrow is up.")
        vbtn = QtWidgets.QHBoxLayout()
        for name, fn in (("Top view", win.top_view), ("Reset view", win.home_view)):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(lambda _=False, f=fn: (self.hide(), f()))
            vbtn.addWidget(b)
        lay.addLayout(vbtn)
        self.open_btn = QtWidgets.QPushButton(f"Back to fields   (now: {win.field.name})")
        self.open_btn.clicked.connect(lambda: (self.hide(), win.back_to_fields()))
        lay.addWidget(self.open_btn)
        ex = QtWidgets.QPushButton("Export to tractor (later)")
        ex.setEnabled(EXPORT_AVAILABLE)      # LATER HOOK: see cutview/export_hook.py. No FieldLevel.xml in v1.
        ex.setToolTip("Not built yet. Cutview v1 writes no tractor files.")
        lay.addWidget(ex)
        from . import __version__
        self.update_btn = QtWidgets.QPushButton(f"Check for update   (this is {__version__})")
        self.update_btn.clicked.connect(lambda: (self.hide(), win.check_for_update()))
        lay.addWidget(self.update_btn)
        self.setFixedWidth(360)


# ====================================================================== main window
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, field: Field):
        super().__init__()
        self.field = field
        self.setWindowTitle(f"Cutview — {field.name} (preview)")
        self.layers = layer_rows(field)
        self.suggestions = []        # suggested ditches not kept yet (never saved)
        self.deleted = []            # (ditch, index, kind) for Ctrl+Z after Delete ditch
        self.edit_start = None       # path when Edit was pressed (Cancel puts it back)
        self.drag = None             # line drag in progress: dict(grab, verts, mode)
        self.hover_on = True
        self.selected = None
        self.mode = "look"          # look | draw | edit
        self.draw_pts = []
        self.draw_snaps = []
        self.draw_ditch = None
        self.edit_verts = None
        self.edit_hist = []
        self.ve = 1.0
        self.marker_xy = None
        self._hover_pos = None
        self.actors = {}
        self.label_actor = None
        self._total_yd3 = None
        self.ox = field.grid.x0 + field.grid.nx * field.grid.res / 2
        self.oy = field.grid.y0 - field.grid.ny * field.grid.res / 2
        self.zref = field.zref
        for k, _, on, op in self.layers:
            field.on[k] = on
            field.opac[k] = op / 100
        field.on["wash"] = True
        field.opac["wash"] = 0.32

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        v = QtWidgets.QVBoxLayout(central)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.vsplit = QtWidgets.QSplitter(Qt.Vertical)
        v.addWidget(self.vsplit, 1)
        top = QtWidgets.QSplitter(Qt.Horizontal)
        self.vsplit.addWidget(top)

        # 3D view with the Menu button on it
        self.viewbox = QtWidgets.QWidget()
        vb = QtWidgets.QGridLayout(self.viewbox)
        vb.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self.viewbox, multi_samples=0, auto_update=False)
        # llvmpipe (no GPU): 4x MSAA doubled the frame time; FXAA smooths lines for much less.
        # auto_update=False: no 5-per-second background re-render; Cutview renders after each change.
        self.plotter.ren_win.SetMultiSamples(0)
        self.plotter.renderer.SetUseFXAA(True)
        self.style = None
        vb.addWidget(self.plotter.interactor, 0, 0)
        self.menu_btn = QtWidgets.QToolButton(self.viewbox)
        self.menu_btn.setText("☰  Menu")
        self.menu_btn.setObjectName("menubtn")
        self.menu_btn.clicked.connect(self.open_menu)
        vb.addWidget(self.menu_btn, 0, 0, alignment=Qt.AlignLeft | Qt.AlignTop)
        self.menu_btn.raise_()
        self.plotter.interactor.setFocusPolicy(Qt.StrongFocus)
        self.plotter.interactor.installEventFilter(self)
        self.plotter.interactor.grabGesture(Qt.PinchGesture)
        top.addWidget(self.viewbox)
        self.menu = MenuPopup(self)

        top.addWidget(self.build_side())
        top.setStretchFactor(0, 1)
        top.setSizes([1500, 360])

        self.profile = Profile()
        self.profile.drain_name = (field.drain_short or "the drain").replace("the ", "", 1)
        if not field.is_field1:
            self.profile.height_note = "ft from the file"
        self.profile.hovered.connect(self.profile_hover)
        self.vsplit.addWidget(self.profile)
        self.vsplit.setStretchFactor(0, 1)
        self.vsplit.setSizes([820, 250])
        self.menu.hover.setChecked(True)
        self.menu.prof.setChecked(True)

        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("status")
        self.statusBar().addWidget(self.status, 1)
        self.tip = QtWidgets.QLabel(None, Qt.ToolTip | Qt.FramelessWindowHint)
        self.tip.setObjectName("tip")
        self.tip.hide()

        self._hover_timer = QtCore.QTimer(self, singleShot=True, interval=25, timeout=self._do_hover)
        self._pud_timer = QtCore.QTimer(self, singleShot=True, interval=40, timeout=self._apply_puddles)
        self._render_timer = QtCore.QTimer(self, singleShot=True, interval=0, timeout=lambda: self.plotter.render())
        self._settings_timer = QtCore.QTimer(self, singleShot=True, interval=350, timeout=self._apply_settings)

        self.build_scene()
        self.home_view()
        first = next((d for d in field.ditches if d.name == "D6"), field.ditches[0] if field.ditches else None)
        if first is not None:
            self.select(first)
        self.update_side()
        for key, seq in (("Return", lambda: self.save_new_ditch()), ("Enter", lambda: self.save_new_ditch()),
                         ("Backspace", self.undo_point), ("Ctrl+Z", self.undo_any), ("Escape", self.escape),
                         ("Delete", self.delete_ditch)):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=seq)

    def closeEvent(self, e):
        try:
            self.tip.hide()
            self.menu.hide()
            self.plotter.close()
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(e)

    # ------------------------------------------------------------------ side panel
    def build_side(self):
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(440)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        w = QtWidgets.QWidget()
        w.setObjectName("side")
        scroll.setWidget(w)
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(12, 10, 12, 10)
        outer = lay
        self.sections = {}

        lay = self.section(outer, "layers", "Layers")
        g = QtWidgets.QGridLayout()
        g.setVerticalSpacing(3)
        self.layer_cb, self.layer_sl = {}, {}
        for i, (k, label, on, op) in enumerate(self.layers):
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(on)
            cb.toggled.connect(lambda v, k=k: self.layer_changed(k))
            sl = QtWidgets.QSlider(Qt.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(op)
            sl.setFixedWidth(100)
            sl.setToolTip("Opacity")
            pc = QtWidgets.QLabel(f"{op}%")
            pc.setObjectName("pct")
            pc.setFixedWidth(34)
            sl.valueChanged.connect(lambda val, k=k, pc=pc: (pc.setText(f"{val}%"), self.layer_changed(k)))
            g.addWidget(cb, i, 0)
            g.addWidget(sl, i, 1)
            g.addWidget(pc, i, 2)
            self.layer_cb[k], self.layer_sl[k] = cb, sl
        lay.addLayout(g)
        r = QtWidgets.QHBoxLayout()
        r.addWidget(QtWidgets.QLabel("Elevation colours"))
        self.elev_combo = QtWidgets.QComboBox()
        self.elev_combo.addItems(list(ELEV_SCALES))
        self.elev_combo.currentTextChanged.connect(self.elev_scale_changed)
        r.addWidget(self.elev_combo, 1)
        lay.addLayout(r)
        self.elev_legend = QtWidgets.QLabel("")
        self.elev_legend.setWordWrap(True)
        self.elev_legend.setObjectName("sub")
        lay.addWidget(self.elev_legend)

        lay = self.section(outer, "puddles", "Puddles")
        self.pud_depth = QtWidgets.QSlider(Qt.Horizontal)
        self.pud_depth.setRange(0, 24)       # half inches
        self.pud_depth.setValue(4)
        self.pud_size = QtWidgets.QSlider(Qt.Horizontal)
        self.pud_size.setRange(0, 80)        # x 250 sq ft
        self.pud_size.setValue(10)
        self.pud_depth_lab = QtWidgets.QLabel()
        self.pud_size_lab = QtWidgets.QLabel()
        for title, sl, lab in (("Min depth", self.pud_depth, self.pud_depth_lab),
                               ("Min puddle size", self.pud_size, self.pud_size_lab)):
            r = QtWidgets.QHBoxLayout()
            r.addWidget(QtWidgets.QLabel(title))
            r.addStretch(1)
            lab.setObjectName("val")
            r.addWidget(lab)
            lay.addLayout(r)
            lay.addWidget(sl)
            sl.valueChanged.connect(self.puddle_changed)
        self.puddle_labels()

        # suggestions (only shown after a Suggest ditch run)
        self.sug_box = QtWidgets.QWidget()
        sb = QtWidgets.QVBoxLayout(self.sug_box)
        sb.setContentsMargins(0, 0, 0, 0)
        sb = self.section(sb, "suggestions", "Suggestions")
        self.sug_msg = QtWidgets.QLabel("")
        self.sug_msg.setObjectName("sugmsg")
        self.sug_msg.setWordWrap(True)
        self.sug_msg.setTextFormat(Qt.RichText)
        sb.addWidget(self.sug_msg)
        self.sug_list = QtWidgets.QListWidget()
        self.sug_list.setObjectName("suglist")
        self.sug_list.setMaximumHeight(150)
        self.sug_list.itemClicked.connect(self.suggestion_clicked)
        sb.addWidget(self.sug_list)
        r = QtWidgets.QHBoxLayout()
        self.keep_all_btn = QtWidgets.QPushButton("Keep all")
        self.keep_all_btn.clicked.connect(self.keep_all_suggestions)
        self.discard_all_btn = QtWidgets.QPushButton("Discard all")
        self.discard_all_btn.clicked.connect(self.discard_all_suggestions)
        r.addWidget(self.keep_all_btn)
        r.addWidget(self.discard_all_btn)
        sb.addLayout(r)
        self.sug_box.setVisible(False)
        outer.addWidget(self.sug_box)

        lay = self.section(outer, "ditch", "Ditch")
        self.nums = QtWidgets.QLabel("")
        self.nums.setObjectName("nums")
        self.nums.setTextFormat(Qt.RichText)
        self.nums.setWordWrap(True)
        lay.addWidget(self.nums)
        self.warn = QtWidgets.QLabel("")
        self.warn.setObjectName("warn")
        self.warn.setWordWrap(True)
        lay.addWidget(self.warn)
        self.ditch_stack = QtWidgets.QStackedWidget()
        lay.addWidget(self.ditch_stack)
        # page 0: nothing selected
        p0 = QtWidgets.QLabel("Click a ditch on the map.\n\nTo draw one: Menu → Start new ditch.")
        p0.setWordWrap(True)
        p0.setAlignment(Qt.AlignTop)
        self.ditch_stack.addWidget(p0)
        # page 1: drawing a new ditch
        p1 = QtWidgets.QWidget()
        l1 = QtWidgets.QVBoxLayout(p1)
        l1.setContentsMargins(0, 0, 0, 0)
        t = QtWidgets.QLabel("<b style='color:#1f5fbf'>New ditch · not saved yet</b><br>"
                             "Click the field to add points.<br>Start at the high end, finish at the outlet.")
        t.setWordWrap(True)
        l1.addWidget(t)
        r = QtWidgets.QHBoxLayout()
        for name, fn in (("Undo last point", self.undo_point), ("Cancel", self.cancel_new_ditch)):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(fn)
            r.addWidget(b)
        l1.addLayout(r)
        self.save_btn = QtWidgets.QPushButton("Save")
        self.save_btn.setObjectName("primary")
        self.save_btn.clicked.connect(lambda: self.save_new_ditch())
        l1.addWidget(self.save_btn)
        l1.addStretch(1)
        self.ditch_stack.addWidget(p1)
        # page 2: selected ditch
        p2 = QtWidgets.QWidget()
        l2 = QtWidgets.QVBoxLayout(p2)
        l2.setContentsMargins(0, 0, 0, 0)
        f = QtWidgets.QFormLayout()
        f.setLabelAlignment(Qt.AlignLeft)
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.editingFinished.connect(self.rename)
        f.addRow("Name", self.name_edit)
        self.spins = {}
        for key, label, lo, hi, step, dec, suf in (
                ("slope_deg", "Side slope", 1, 45, 0.5, 1, "°"),
                ("min_grade_pct", "Min grade", 0.0, 5, 0.01, 2, " %"),
                ("min_depth_ft", "Min depth", 0, 10, 0.05, 2, " ft"),
                ("opt_depth_ft", "Optimal depth", 0, 10, 0.05, 2, " ft"),
                ("max_depth_ft", "Max depth", 0, 15, 0.1, 2, " ft")):
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(dec)
            sp.setSuffix(suf)
            sp.setKeyboardTracking(False)
            sp.valueChanged.connect(self.settings_changed)
            f.addRow(label, sp)
            self.spins[key] = sp
        l2.addLayout(f)
        self.sug_note = QtWidgets.QLabel("Suggested by Cutview (least dirt).")
        self.sug_note.setObjectName("hint")
        self.sug_note.setWordWrap(True)
        l2.addWidget(self.sug_note)
        r = QtWidgets.QHBoxLayout()
        self.keep_btn = QtWidgets.QPushButton("Keep")
        self.keep_btn.setObjectName("primary")
        self.keep_btn.clicked.connect(self.keep_suggestion)
        self.discard_btn = QtWidgets.QPushButton("Discard")
        self.discard_btn.clicked.connect(self.discard_suggestion)
        r.addWidget(self.keep_btn)
        r.addWidget(self.discard_btn)
        self.keep_row = QtWidgets.QWidget()
        self.keep_row.setLayout(r)
        l2.addWidget(self.keep_row)
        note = QtWidgets.QLabel("Depths are Cutview starting values.")
        note.setObjectName("sub")
        note.setWordWrap(True)
        l2.addWidget(note)
        r = QtWidgets.QHBoxLayout()
        self.edit_btn = QtWidgets.QPushButton("Edit")
        self.edit_btn.setObjectName("primary")
        self.edit_btn.setToolTip("Change the line: move, add or remove its points")
        self.edit_btn.clicked.connect(self.toggle_edit)
        r.addWidget(self.edit_btn)
        self.cancel_edit_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_edit_btn.setToolTip("Put the line back the way it was")
        self.cancel_edit_btn.clicked.connect(self.cancel_edit)
        r.addWidget(self.cancel_edit_btn)
        l2.addLayout(r)
        r = QtWidgets.QHBoxLayout()
        self.rev_btn = QtWidgets.QPushButton("Reverse flow")
        self.rev_btn.clicked.connect(self.reverse)
        r.addWidget(self.rev_btn)
        l2.addLayout(r)
        r = QtWidgets.QHBoxLayout()
        self.plan_btn = QtWidgets.QPushButton("Back to plan")
        self.plan_btn.clicked.connect(self.back_to_plan)
        r.addWidget(self.plan_btn)
        self.del_btn = QtWidgets.QPushButton("Delete ditch")
        self.del_btn.clicked.connect(self.delete_ditch)
        r.addWidget(self.del_btn)
        l2.addLayout(r)
        self.drag_row = QtWidgets.QWidget()
        r = QtWidgets.QHBoxLayout(self.drag_row)
        r.setContentsMargins(0, 0, 0, 0)
        r.addWidget(QtWidgets.QLabel("Dragging the line moves"))
        self.drag_mode = QtWidgets.QComboBox()
        self.drag_mode.addItems(["A stretch", "The whole ditch"])
        r.addWidget(self.drag_mode, 1)
        l2.addWidget(self.drag_row)
        self.drag_hint = QtWidgets.QLabel("Close but not quite? Press Edit, then grab the dashed line and pull it.")
        self.drag_hint.setObjectName("sub")
        self.drag_hint.setWordWrap(True)
        l2.addWidget(self.drag_hint)
        self.edit_hint = QtWidgets.QLabel("Drag a dot to move it. Click the line to add a dot. Right-click "
                                          "(or press and hold) a dot to remove it. Drag the line to bend a stretch. "
                                          "Done keeps it, Cancel puts it back.")
        self.edit_hint.setWordWrap(True)
        self.edit_hint.setObjectName("hint")
        l2.addWidget(self.edit_hint)
        self.undo_edit_btn = QtWidgets.QPushButton("Undo last edit")
        self.undo_edit_btn.clicked.connect(self.undo_edit)
        l2.addWidget(self.undo_edit_btn)
        l2.addStretch(1)
        self.ditch_stack.addWidget(p2)

        self.totals = QtWidgets.QLabel("")
        self.totals.setObjectName("sub")
        self.totals.setWordWrap(True)
        lay.addWidget(self.totals)
        lay = self.section(outer, "ditches", "Ditches")
        self.ditch_list = QtWidgets.QWidget()
        self.ditch_list_lay = QtWidgets.QVBoxLayout(self.ditch_list)
        self.ditch_list_lay.setContentsMargins(0, 0, 0, 0)
        self.ditch_list_lay.setSpacing(1)
        self._ditch_list_sig = None
        lay.addWidget(self.ditch_list)
        outer.addStretch(1)
        return scroll

    # collapsible panel sections: a ▾/▸ header folds the part under it; open / shut is remembered
    def section(self, parent_lay, key, title):
        """Add a foldable section to parent_lay and return the layout its contents go into."""
        open_ = self.panel_state().get(key, True)
        head = QtWidgets.QPushButton()
        head.setObjectName("sechead")
        head.setCheckable(True)
        head.setChecked(open_)
        head.setFlat(True)
        head.setCursor(Qt.PointingHandCursor)
        head.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        body = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 0, 4)
        body.setVisible(open_)

        def show(on, head=head, body=body, title=title):
            head.setText(("▾  " if on else "▸  ") + title)
            body.setVisible(on)
        show(open_)

        def toggled(on, key=key, show=show):
            show(on)
            st = self.panel_state()
            st[key] = bool(on)
            self.save_panel_state(st)
        head.toggled.connect(toggled)
        parent_lay.addWidget(head)
        parent_lay.addWidget(body)
        self.sections[key] = (head, body)
        return bl

    @staticmethod
    def panel_state_file():
        return os.path.join(S.settings_dir(), "panel.json")

    def panel_state(self):
        import json
        try:
            with open(self.panel_state_file(), encoding="utf-8") as fh:
                d = json.load(fh)
            return d if isinstance(d, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def save_panel_state(self, st):
        import json
        try:
            p = self.panel_state_file()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(st, fh, indent=1)
            os.replace(p + ".tmp", p)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def h(text):
        lab = QtWidgets.QLabel(text)
        lab.setObjectName("h")
        return lab

    # ------------------------------------------------------------------ scene
    def local(self, x, y, z):
        return np.c_[np.asarray(x) - self.ox, np.asarray(y) - self.oy, np.asarray(z) - self.zref]

    def drape(self, x, y):
        z = self.field.surface_at(np.asarray(x, "f8"), np.asarray(y, "f8"))
        return np.where(np.isfinite(z), z, self.zref)

    def build_scene(self):
        f = self.field
        p = self.plotter
        p.set_background((0.80, 0.86, 0.93), top=(0.50, 0.66, 0.86))
        self.terrain = Terrain(p.renderer, f, self.ox, self.oy, self.zref)
        self.terrain.set_elev_cmap(ELEV_SCALES.get(f.elev_scale, "turbo"))
        self.apply_raster_layers()
        self.update_lines()
        self.update_static_vectors()
        self.style = MapStyle(self)
        p.iren.interactor.SetInteractorStyle(self.style)
        try:
            p.iren.clear_key_event_callbacks()
        except Exception:  # noqa: BLE001
            pass
        self.update_elev_legend()
        self._lod_timer = QtCore.QTimer(self, singleShot=True, interval=140, timeout=self.update_lod)
        p.camera.AddObserver("ModifiedEvent", lambda *a: self._lod_timer.start())
        self._init_compass()
        self._in_guard = False
        p.renderer.AddObserver("StartEvent", self._before_render)    # every redraw: keep the field on screen

    def apply_raster_layers(self):
        f = self.field
        for k in ("ortho", "elev", "hillshade", "puddles", "shape", "wash"):
            self.terrain.set_layer(k, f.opac.get(k, 1.0) if f.on.get(k) else 0.0)

    def update_lod(self, budget=0.25):
        """Load finer ground / sharper ortho where the camera now looks (a little at a time)."""
        if self.style is not None and self.style.GetState() != 0:     # still dragging: wait
            self._lod_timer.start()
            return
        done, changed = self.terrain.update(time_budget=budget)
        if changed:
            self.plotter.render()
        if not done:
            self._lod_timer.start(1)

    def lod_stats(self):
        return self.terrain.counts()

    def _set_actor(self, key, pd, **kw):
        p = self.plotter
        if key in self.actors:
            p.remove_actor(self.actors.pop(key), render=False)
        if pd is None:
            return None
        a = p.add_mesh(pd, lighting=False, render=False, show_scalar_bar=False, **kw)
        a.SetScale(1, 1, self.ve)
        try:
            m = a.GetMapper()
            m.SetResolveCoincidentTopologyToPolygonOffset()
            m.SetRelativeCoincidentTopologyLineOffsetParameters(-2, -20)
            m.SetRelativeCoincidentTopologyPointOffsetParameter(-30)
        except Exception:  # noqa: BLE001
            pass
        self.actors[key] = a
        return a

    def lines3d(self, polys2d, lift=LIFT):
        out = []
        for p in polys2d:
            p = np.asarray(p)
            if len(p) < 2:
                continue
            z = self.drape(p[:, 0], p[:, 1]) + lift
            out.append(self.local(p[:, 0], p[:, 1], z))
        return polylines_pd(out)

    def update_static_vectors(self):
        f = self.field
        dash = lambda L, a, b: sum((dashify(c, a, b) for c in L), [])
        self._set_actor("west", self.lines3d(dash(f.vec["west"], 4, 6)), color=DRAIN_RGB, line_width=1)
        self._set_actor("boundary", self.lines3d(f.vec["boundary"], 0.2), color=(1, 1, 1), line_width=1.5)
        self._set_actor("dropped", self.lines3d(dash(f.vec["dropped"], 5, 5)), color=(0.55, 0.55, 0.55), line_width=2)
        self.apply_line_layers()

    def update_lines(self):
        f = self.field
        bots = [e[:, :2] for d in f.ditches for e in d.edges]
        self._set_actor("cut_bottom", self.lines3d(bots), color=BOT_RGB, line_width=3)
        self._set_actor("cut_top", self.lines3d(f.top_lines()), color=TOP_RGB, line_width=2.5)
        self.update_labels()
        self.update_selected_line()
        self.apply_line_layers()

    def update_labels(self):
        p = self.plotter
        if self.label_actor is not None:
            p.remove_actor(self.label_actor, render=False)
            self.label_actor = None
        f = self.field
        if not (f.on.get("cut") and f.ditches):
            return
        pts, names = [], []
        for d in f.ditches:
            k = len(d.x) // 2
            z = self.drape(d.x[k:k + 1], d.y[k:k + 1])[0] + 1.0
            q = self.local([d.x[k]], [d.y[k]], [z])[0]
            q[2] *= self.ve
            pts.append(q)
            names.append(d.name)
        self.label_actor = p.add_point_labels(np.array(pts), names, font_size=15, text_color="white", bold=True,
                                              shape=None, show_points=False, always_visible=True, render=False,
                                              shadow=True)

    def update_selected_line(self):
        d = self.selected
        if d is None or self.mode == "draw":
            self._set_actor("sel", None)
            return
        verts = self.edit_verts if (self.mode == "edit" and self.edit_verts is not None) else None
        line = np.c_[d.x, d.y] if verts is None else verts
        self._set_actor("sel", self.lines3d(dashify(line, 2.5, 5), LIFT * 1.5), color=(1.0, 0.95, 0.55), line_width=1.2)
        if self.mode == "edit":
            v = self.edit_verts
            z = self.drape(v[:, 0], v[:, 1]) + LIFT * 2
            self._set_actor("handles", pv.PolyData(self.local(v[:, 0], v[:, 1], z)), color=(1.0, 0.6, 0.1),
                            point_size=13, render_points_as_spheres=True)
        else:
            self._set_actor("handles", None)

    def update_draw_actors(self):
        if not self.draw_pts:
            self._set_actor("draw_line", None)
            self._set_actor("draw_pts", None)
            return
        v = np.array(self.draw_pts)
        z = self.drape(v[:, 0], v[:, 1]) + LIFT * 2
        P = self.local(v[:, 0], v[:, 1], z)
        if len(v) >= 2:
            dense = np.vstack([np.c_[np.linspace(a[0], b[0], 30), np.linspace(a[1], b[1], 30)]
                               for a, b in zip(v[:-1], v[1:])])
            self._set_actor("draw_line", self.lines3d([dense], LIFT * 2), color=PATH_RGB, line_width=3.5)
        else:
            self._set_actor("draw_line", None)
        self._set_actor("draw_pts", pv.PolyData(P), color=(1, 1, 1), point_size=12, render_points_as_spheres=True)

    def apply_line_layers(self):
        f = self.field
        vis = {"cut_bottom": "cut", "cut_top": "cut", "west": "west", "boundary": "boundary", "dropped": "dropped"}
        for a, k in vis.items():
            if a in self.actors:
                self.actors[a].SetVisibility(bool(f.on.get(k)))
                self.actors[a].GetProperty().SetOpacity(f.opac.get(k, 1.0))
        if self.label_actor is not None:
            self.label_actor.SetVisibility(bool(f.on.get("cut")))

    def after_field_change(self, boxes=None):
        """Push everything that the field model just recomputed into the 3D scene and panel."""
        self._total_yd3 = None
        self.terrain.refresh_boxes(self.field.dirty if boxes is None else boxes)
        self.update_lines()
        self.update_side()
        self.plotter.render()

    # ------------------------------------------------------------------ camera
    def home_view(self):
        c = self.plotter.camera
        self.plotter.disable_parallel_projection()
        G = self.field.grid
        k = max(G.nx * G.res / 1788.0, G.ny * G.res / 940.0)       # 1.0 for Field 1
        c.focal_point = (0, 40 * k, 0)
        c.position = (0, -1500 * k, 1250 * k)
        c.up = (0, 0, 1)
        c.view_angle = 30
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def top_view(self):
        """Whole field straight down, true orthographic (no perspective). Rotating goes back to 3D."""
        c = self.plotter.camera
        G = self.field.grid
        w, h = self.plotter.renderer.GetSize()
        W, H = G.nx * G.res, G.ny * G.res
        c.focal_point = (0, 0, 0)
        c.position = (0, 0, 3000)
        c.up = (0, 1, 0)
        c.view_angle = 30
        self.plotter.enable_parallel_projection()
        c.parallel_scale = 0.53 * max(H, W * max(h, 1) / max(w, 1))
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def to_perspective(self):
        """Leave the orthographic top view, keeping what is on screen about the same size."""
        c = self.plotter.camera
        if not c.GetParallelProjection():
            return
        ps = c.GetParallelScale()
        fp, pos = np.array(c.GetFocalPoint()), np.array(c.GetPosition())
        dvec = (pos - fp) / max(np.linalg.norm(pos - fp), 1e-9)
        c.SetParallelProjection(False)
        c.SetViewAngle(30)
        dist = ps / math.tan(math.radians(15))
        c.SetPosition(*(fp + dvec * dist))
        self.plotter.reset_camera_clipping_range()

    def look_at(self, x, y, dist=180, elev_deg=38, az_deg=-20):
        z = (self.drape([x], [y])[0] - self.zref) * self.ve
        fx, fy = x - self.ox, y - self.oy
        a, e = math.radians(az_deg), math.radians(elev_deg)
        c = self.plotter.camera
        c.SetParallelProjection(False)
        c.SetViewAngle(30)
        c.focal_point = (fx, fy, z)
        c.position = (fx + dist * math.cos(e) * math.sin(a), fy - dist * math.cos(e) * math.cos(a), z + dist * math.sin(e))
        c.up = (0, 0, 1)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def pick(self, px, py):
        """Ray from the screen point to the ground (work-grid surface). Returns UTM (x, y) or None."""
        ren = self.plotter.renderer
        ends = []
        for zd in (0.0, 1.0):
            ren.SetDisplayPoint(px, py, zd)
            ren.DisplayToWorld()
            w = ren.GetWorldPoint()
            ends.append(np.array(w[:3]) / (w[3] if w[3] else 1.0))
        p0, p1 = ends
        f = self.field
        G = f.grid
        hx, hy = G.nx * G.res / 2 + 5, G.ny * G.res / 2 + 5
        zmin = (f.zmin_all - self.zref - 2) * self.ve
        zmax = (f.zmax_all - self.zref + 2) * self.ve
        lo, hi = np.array([-hx, -hy, zmin]), np.array([hx, hy, zmax])
        dvec = p1 - p0
        t0, t1 = 0.0, 1.0
        for i in range(3):
            if abs(dvec[i]) < 1e-12:
                if p0[i] < lo[i] or p0[i] > hi[i]:
                    return None
                continue
            ta, tb = (lo[i] - p0[i]) / dvec[i], (hi[i] - p0[i]) / dvec[i]
            t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 >= t1:
            return None

        def ground(tt):
            P = p0[None, :] + tt[:, None] * dvec[None, :]
            X, Y = P[:, 0] + self.ox, P[:, 1] + self.oy
            return P, X, Y, (f.surface_at(X, Y) - self.zref) * self.ve

        for _ in range(2):          # coarse march, then a fine march around the first crossing
            t = np.linspace(t0, t1, 2000)
            P, X, Y, zt = ground(t)
            below = np.isfinite(zt) & (P[:, 2] <= zt)
            if not below.any():
                return None
            k = int(np.argmax(below))
            if k == 0:
                return float(X[0]), float(Y[0])
            t0, t1 = t[k - 1], t[k]
        a, b = P[k - 1, 2] - zt[k - 1], P[k, 2] - zt[k]
        fr = a / (a - b) if np.isfinite(a) and a != b else 1.0
        return float(X[k - 1] + fr * (X[k] - X[k - 1])), float(Y[k - 1] + fr * (Y[k] - Y[k - 1]))

    def m_per_px(self, x, y):
        """Ground metres per screen pixel near (x, y) (for snapping and grab distances)."""
        c = self.plotter.camera
        h = max(self.plotter.renderer.GetSize()[1], 1)
        if c.GetParallelProjection():
            return 2 * c.GetParallelScale() / h
        z = (self.drape([x], [y])[0] - self.zref) * self.ve
        d = np.linalg.norm(np.array(c.GetPosition()) - np.array([x - self.ox, y - self.oy, z]))
        return d * 2 * math.tan(math.radians(c.GetViewAngle()) / 2) / h

    def world_to_display(self, x, y):
        z = (self.drape([x], [y])[0] - self.zref) * self.ve
        ren = self.plotter.renderer
        ren.SetWorldPoint(x - self.ox, y - self.oy, z, 1.0)
        ren.WorldToDisplay()
        d = ren.GetDisplayPoint()
        return d[0], d[1]

    # ------------------------------------------------------------------ view buttons and keys (no mouse needed)
    def _cam(self):
        c = self.plotter.camera
        return c, np.array(c.GetFocalPoint(), float), np.array(c.GetPosition(), float), np.array(c.GetViewUp(), float)

    # ------------------------------------------------------------------ never lose the field
    def view_limits(self):
        """Field extent in scene units: half width / height (m), margin, ground z range, zoom limits."""
        G, f = self.field.grid, self.field
        W, H = G.nx * G.res, G.ny * G.res
        big = max(W, H)
        zlo = (getattr(f, "zmin_all", self.zref) - self.zref) * self.ve
        zhi = (getattr(f, "zmax_all", self.zref) - self.zref) * self.ve
        return dict(hw=W / 2, hh=H / 2, margin=0.05 * big, zlo=zlo, zhi=zhi,
                    dmin=3.0, dmax=1.6 * big, smin=3.0, smax=0.8 * big, above=1.5)

    def ground_z_scene(self, sx, sy):
        """Ground height (scene z) under a scene point; outside the field the nearest field edge counts."""
        L = self.view_limits()
        x = min(max(sx, -L["hw"]), L["hw"]) + self.ox
        y = min(max(sy, -L["hh"]), L["hh"]) + self.oy
        return float((self.drape([x], [y])[0] - self.zref) * self.ve)

    def keep_in_view(self):
        """Clamp the camera so the field can never leave the screen: the focal point stays over the field (plus a
        small margin), zoom out stops while the field is still in view, zoom in stops before the ground, and the
        camera stays above the ground. Returns True when something was changed."""
        c = self.plotter.camera
        L = self.view_limits()
        fp = np.array(c.GetFocalPoint(), float)
        pos = np.array(c.GetPosition(), float)
        if not (np.all(np.isfinite(fp)) and np.all(np.isfinite(pos))):
            self.home_view()
            return True
        fp0, pos0 = fp.copy(), pos.copy()
        m = L["margin"]
        zpad = max(L["zhi"] - L["zlo"], 1.0) * 0.5 + 5.0
        t = np.array([min(max(fp[0], -L["hw"] - m), L["hw"] + m),
                      min(max(fp[1], -L["hh"] - m), L["hh"] + m),
                      min(max(fp[2], L["zlo"] - zpad), L["zhi"] + zpad)])
        pos += t - fp                                     # slide camera and focal point together: same angle
        fp = t
        if c.GetParallelProjection():
            ps = c.GetParallelScale()
            ps2 = min(max(ps, L["smin"]), L["smax"])
            if ps2 != ps:
                c.SetParallelScale(ps2)
            changed = ps2 != ps
        else:
            changed = False
            v = pos - fp
            d = float(np.linalg.norm(v))
            if d < 1e-9:
                v, d = np.array([0.0, -0.6, 0.8]), 1.0
            d2 = min(max(d, L["dmin"]), L["dmax"])
            pos = fp + v / d * d2
            gz = self.ground_z_scene(pos[0], pos[1]) + L["above"]
            if pos[2] < gz:                                # never under (or skimming) the ground
                pos[2] = gz
                if pos[2] <= fp[2] + 0.5:                  # looking up or flat: look down a little instead
                    fp[2] = pos[2] - max(0.05 * d2, 0.5)
        upfix = False
        if not c.GetParallelProjection():
            dop = (fp - pos) / max(float(np.linalg.norm(fp - pos)), 1e-12)
            upv = np.array(c.GetViewUp(), float)
            if dop[2] > -0.999 and upv[2] <= 1e-3:         # upside down or rolled flat: put the sky back on top
                upfix = True
        if upfix or changed or not (np.allclose(fp, fp0) and np.allclose(pos, pos0)):
            c.SetFocalPoint(*fp)
            c.SetPosition(*pos)
            if upfix:
                c.SetViewUp(0, 0, 1)
                c.OrthogonalizeViewUp()
            self.plotter.renderer.ResetCameraClippingRange()
            return True
        return False

    def _before_render(self, *_):
        if self._in_guard:
            return
        self._in_guard = True
        try:
            self.keep_in_view()
            self.update_compass()
        except Exception:  # noqa: BLE001   never stop a redraw
            pass
        finally:
            self._in_guard = False

    # ------------------------------------------------------------------ orientation marker (display only)
    def _init_compass(self):
        """Small 3D compass in the bottom-right corner: a ground plate with a red N arrow, E / S / W letters and a
        blue up arrow. It turns and tilts with the view, so heading and tilt show at a glance. Not clickable."""
        from vtkmodules.vtkFiltersSources import vtkArrowSource, vtkCylinderSource
        from vtkmodules.vtkFiltersGeneral import vtkTransformFilter
        from vtkmodules.vtkCommonTransforms import vtkTransform
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkPropAssembly
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget

        def part(src, ops, rgb, opacity=1.0):
            tr = vtkTransform()
            for op, *args in ops:
                getattr(tr, op)(*args)
            f = vtkTransformFilter()
            f.SetInputConnection(src.GetOutputPort())
            f.SetTransform(tr)
            m = vtkPolyDataMapper()
            m.SetInputConnection(f.GetOutputPort())
            act = vtkActor()
            act.SetMapper(m)
            pr = act.GetProperty()
            pr.SetColor(*rgb)
            pr.SetOpacity(opacity)
            pr.SetAmbient(0.35)
            act.PickableOff()
            return act

        plate = vtkCylinderSource()
        plate.SetRadius(1.0)
        plate.SetHeight(0.06)
        plate.SetResolution(48)
        north = vtkArrowSource()
        north.SetTipLength(0.38)
        north.SetTipRadius(0.16)
        north.SetShaftRadius(0.05)
        up = vtkArrowSource()
        up.SetTipLength(0.3)
        up.SetTipRadius(0.12)
        up.SetShaftRadius(0.035)
        asm = vtkPropAssembly()
        asm.AddPart(part(plate, [("RotateX", 90.0)], (0.86, 0.86, 0.84), 0.85))          # flat on the ground
        asm.AddPart(part(north, [("Translate", 0, -0.55, 0.05), ("RotateZ", 90.0), ("Scale", 1.6, 1.0, 1.0)],
                         (0.72, 0.12, 0.12)))                                            # red arrow to north
        asm.AddPart(part(up, [("RotateY", -90.0), ("Scale", 0.9, 1.0, 1.0)], (0.15, 0.35, 0.75)))  # blue: up
        from vtkmodules.vtkRenderingFreeType import vtkVectorText
        self._cmp_letters = []
        for k, x, y, rgb, sc in (("N", 0.0, 1.5, (0.72, 0.12, 0.12), 0.62), ("S", 0.0, -1.5, (0.2, 0.2, 0.2), 0.48),
                                 ("E", 1.5, 0.0, (0.2, 0.2, 0.2), 0.48), ("W", -1.5, 0.0, (0.2, 0.2, 0.2), 0.48)):
            vt = vtkVectorText()
            vt.SetText(k)
            # vector text is ~1 unit tall from (0,0): centre it on (x, y); update_compass turns it to face the eye
            act = part(vt, [("Translate", x, y, 0.04), ("Scale", sc, sc, sc), ("Translate", -0.4, -0.5, 0)], rgb)
            asm.AddPart(act)
            self._cmp_letters.append((act, (x, y, 0.04)))
        w = vtkOrientationMarkerWidget()
        w.SetOrientationMarker(asm)
        w.SetInteractor(self.plotter.iren.interactor)
        w.SetViewport(0.88, 0.0, 1.0, 0.20)
        w.SetEnabled(1)
        w.InteractiveOff()                                   # never clickable or draggable
        self._compass = w
        self._compass_prop = asm

    def north_screen_angle(self):
        """Angle (radians, anticlockwise from screen-up) at which north points on screen."""
        c = self.plotter.camera
        fp = np.array(c.GetFocalPoint(), float)
        d = max(float(np.linalg.norm(np.array(c.GetPosition()) - fp)) * 0.05, 1.0)
        a, b = self.to_display(fp), self.to_display(fp + np.array([0.0, d, 0.0]))
        v = b - a
        if float(np.hypot(*v)) < 1e-6:
            up = np.array(c.GetViewUp(), float)
            return math.atan2(-up[0], up[1])
        return math.atan2(-v[0], v[1])

    def update_compass(self):
        """Keep the compass letters upright and facing the eye (the plate and arrows turn with the map)."""
        if not getattr(self, "_cmp_letters", None):
            return
        from vtkmodules.vtkCommonTransforms import vtkTransform
        c = self.plotter.camera
        fp, pos = np.array(c.GetFocalPoint(), float), np.array(c.GetPosition(), float)
        dop = (fp - pos) / max(float(np.linalg.norm(fp - pos)), 1e-12)
        fwd = dop[:2] if np.hypot(*dop[:2]) > 1e-3 else np.array(c.GetViewUp(), float)[:2]
        heading = math.degrees(math.atan2(-fwd[0], fwd[1]))
        stand = min(max(90.0 - math.degrees(math.asin(float(np.clip(-dop[2], -1, 1)))), 0.0), 90.0)
        for act, (x, y, z) in self._cmp_letters:
            t = vtkTransform()
            t.PostMultiply()
            t.Translate(-x, -y, -z)
            t.RotateX(stand)
            t.RotateZ(heading)
            t.Translate(x, y, z)
            act.SetUserTransform(t)

    def _cam_done(self):
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def _ray(self, px, py):
        ren = self.plotter.renderer
        ends = []
        for zd in (0.0, 1.0):
            ren.SetDisplayPoint(px, py, zd)
            ren.DisplayToWorld()
            w = ren.GetWorldPoint()
            ends.append(np.array(w[:3]) / (w[3] if w[3] else 1.0))
        return ends[0], ends[1] - ends[0]

    def ground_point(self, px, py):
        """Scene point (local, exaggerated z) of the DTM surface under a screen point, or None (sky)."""
        hit = self.pick(px, py)
        if hit is None:
            return None
        z = (self.drape([hit[0]], [hit[1]])[0] - self.zref) * self.ve
        return np.array([hit[0] - self.ox, hit[1] - self.oy, z])

    def to_display(self, P):
        ren = self.plotter.renderer
        ren.SetWorldPoint(float(P[0]), float(P[1]), float(P[2]), 1.0)
        ren.WorldToDisplay()
        return np.array(ren.GetDisplayPoint()[:2])

    def screen_centre(self):
        w, h = self.plotter.renderer.GetSize()
        return w / 2, h / 2

    def pivot_at(self, px=None, py=None):
        """The ground point to turn / tilt about: under the pointer, or under the middle of the screen."""
        if px is None:
            px, py = self.screen_centre()
        P = self.ground_point(px, py)
        return np.array(self.plotter.camera.GetFocalPoint(), float) if P is None else P

    @staticmethod
    def _rot(axis, ang):
        axis = np.asarray(axis, float) / max(float(np.linalg.norm(axis)), 1e-12)
        x, y, z = axis
        c, s_, t = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
        return np.array([[t * x * x + c, t * x * y - s_ * z, t * x * z + s_ * y],
                         [t * x * y + s_ * z, t * y * y + c, t * y * z - s_ * x],
                         [t * x * z - s_ * y, t * y * z + s_ * x, t * z * z + c]])

    TILT_MIN, TILT_MAX = 5.0, 89.0      # degrees the view looks down; never under the ground, never past straight down

    def look_down_deg(self):
        c, fp, pos, _ = self._cam()
        dop = (fp - pos) / max(float(np.linalg.norm(fp - pos)), 1e-12)
        return math.degrees(math.asin(float(np.clip(-dop[2], -1, 1))))

    def orbit(self, P, turn_deg=0.0, tilt_deg=0.0):
        """Google Earth style: turn about the vertical through P, tilt about the screen's level axis through P.
        Camera and focal point move together, so P stays where it is on screen and nothing jumps."""
        c, fp, pos, up = self._cam()
        P = np.asarray(P, float)
        if turn_deg:
            R = self._rot((0, 0, 1), math.radians(-turn_deg))
            pos, fp, up = P + R @ (pos - P), P + R @ (fp - P), R @ up
        if tilt_deg:
            dop = (fp - pos) / max(float(np.linalg.norm(fp - pos)), 1e-12)
            e = math.degrees(math.asin(float(np.clip(-dop[2], -1, 1))))
            d = min(max(e + tilt_deg, self.TILT_MIN), self.TILT_MAX) - e
            right = np.cross(dop, up)
            right[2] = 0
            if abs(d) > 1e-9 and np.linalg.norm(right) > 1e-9:
                R = self._rot(right, math.radians(-d))
                pos, fp = P + R @ (pos - P), P + R @ (fp - P)
                up = np.array([0.0, 0.0, 1.0])
        c.SetPosition(*pos)
        c.SetFocalPoint(*fp)
        c.SetViewUp(*up)
        if tilt_deg:
            c.OrthogonalizeViewUp()
        self._cam_done()

    def _refocus(self, P):
        """Put the focal point on P, which must be on the line of sight through the screen centre (no jump)."""
        self.plotter.camera.SetFocalPoint(*np.asarray(P, float))

    def view_rotate(self, deg):
        """Turn the map on screen by `deg` (positive = anticlockwise) about the ground under the screen centre."""
        self.tip.hide()
        P = self.pivot_at()
        self._refocus(P)
        self.orbit(P, turn_deg=deg)

    def view_tilt(self, deg):
        """Positive looks more from straight above, negative more from the side (5° to 89° looking down)."""
        self.tip.hide()
        self.to_perspective()
        P = self.pivot_at()
        self._refocus(P)
        self.orbit(P, tilt_deg=deg)

    # mouse / touchpad drags (MapStyle calls these)
    def begin_orbit(self, px, py):
        self.tip.hide()
        self.to_perspective()
        self._pivot = self.pivot_at(px, py)

    def orbit_drag(self, dx, dy):
        self.orbit(self._pivot, turn_deg=dx * 0.4, tilt_deg=-dy * 0.3)

    def begin_pan(self, px, py):
        """Grab the ground under the pointer; dragging keeps that spot under the pointer."""
        self.tip.hide()
        G = self.ground_point(px, py)
        if G is None:
            p0, dv = self._ray(px, py)
            G = p0 + dv * (-p0[2] / dv[2]) if abs(dv[2]) > 1e-12 and -p0[2] / dv[2] > 0 else None
        self._pan_anchor = G

    def pan_drag(self, px, py):
        G = getattr(self, "_pan_anchor", None)
        if G is None:
            return
        p0, dv = self._ray(px, py)
        if abs(dv[2]) < 1e-12:
            return
        t = (G[2] - p0[2]) / dv[2]
        if t <= 0:
            return                               # pointer above the horizon
        shift = G - (p0 + t * dv)
        shift[2] = 0
        c, fp, pos, _ = self._cam()
        lim = 0.5 * float(np.linalg.norm(pos - fp))
        n = float(np.linalg.norm(shift))
        if n > lim:
            shift *= lim / n
        c.SetPosition(*(pos + shift))
        c.SetFocalPoint(*(fp + shift))
        self._cam_done()

    def view_zoom(self, direction, factor=None):
        w, h = self.plotter.renderer.GetSize()
        self.zoom_at(w / 2, h / 2, direction, factor)

    def eventFilter(self, obj, ev):
        """3D view without a mouse: touchpad two-finger scroll turns (sideways) and tilts (up / down); pinch,
        Ctrl+scroll and a plain mouse wheel zoom; arrows turn / tilt; + and - zoom."""
        if obj is self.plotter.interactor:
            t = ev.type()
            if t == QtCore.QEvent.Wheel:
                return self._wheel(ev)
            if t == QtCore.QEvent.NativeGesture:
                g = ev.gestureType()
                if g == Qt.ZoomNativeGesture:
                    self.zoom_at(*self.event_display(ev), 1, factor=1 / max(1 + ev.value(), 0.2))
                    return True
                if g == Qt.RotateNativeGesture:
                    self.view_rotate(ev.value())
                    return True
                return False
            if t == QtCore.QEvent.KeyPress:
                fn = {Qt.Key_Left: lambda: self.view_rotate(10), Qt.Key_Right: lambda: self.view_rotate(-10),
                      Qt.Key_Up: lambda: self.view_tilt(5), Qt.Key_Down: lambda: self.view_tilt(-5),
                      Qt.Key_Plus: lambda: self.view_zoom(1), Qt.Key_Equal: lambda: self.view_zoom(1),
                      Qt.Key_Minus: lambda: self.view_zoom(-1), Qt.Key_Underscore: lambda: self.view_zoom(-1),
                      Qt.Key_Home: self.home_view}.get(ev.key())
                if fn is not None:
                    fn()
                    return True
            elif t == QtCore.QEvent.Gesture:
                g = ev.gesture(Qt.PinchGesture)
                if g is not None:
                    sf = g.scaleFactor()
                    if sf > 0 and abs(sf - 1) > 1e-3:
                        self.view_zoom(1, factor=1 / sf)
                    ev.accept(g)
                    return True
        return super().eventFilter(obj, ev)

    def event_display(self, ev):
        """Qt event position -> VTK display pixels (device pixels, y up)."""
        w = self.plotter.interactor
        r = w.devicePixelRatioF()
        p = ev.position()
        return p.x() * r, (w.height() - p.y()) * r

    @staticmethod
    def is_touchpad_scroll(ev):
        """A two-finger touchpad scroll, not a mouse wheel click. Windows sends touchpad scrolls as small wheel
        steps (not whole 120 notches) and often sideways; Linux / macOS also give pixel deltas or a scroll phase."""
        from PySide6.QtGui import QInputDevice
        dev = ev.device()
        if dev is not None and dev.type() == QInputDevice.DeviceType.TouchPad:
            return True
        if not ev.pixelDelta().isNull() or ev.phase() != Qt.NoScrollPhase:
            return True
        a = ev.angleDelta()
        return a.x() != 0 or a.y() % 120 != 0

    def _wheel(self, ev):
        a, px = ev.angleDelta(), ev.pixelDelta()
        if ev.modifiers() & Qt.ControlModifier:                   # Ctrl+scroll, and a Windows touchpad pinch
            dy = a.y() or px.y()
            if dy:
                self.zoom_at(*self.event_display(ev), 1, factor=0.8 ** (dy / 120))
            return True
        if not self.is_touchpad_scroll(ev):
            return False                                          # mouse wheel: VTK zooms toward the pointer
        if not px.isNull():
            dx, dy = px.x() * 0.3, px.y() * 0.15
        else:
            dx, dy = a.x() * 0.12, a.y() * 0.06
        if ev.inverted():
            dx, dy = -dx, -dy
        if abs(dx) >= abs(dy):
            self.view_rotate(dx)
        else:
            self.view_tilt(dy)
        return True

    def zoom_at(self, px, py, direction, factor=None):
        self.tip.hide()
        c = self.plotter.camera
        f = factor if factor else (0.8 if direction > 0 else 1.25)
        hit = self.pick(px, py)
        if c.GetParallelProjection():
            ps = c.GetParallelScale()
            if hit is not None:
                H = np.array([hit[0] - self.ox, hit[1] - self.oy, 0.0])
                fp, pos = np.array(c.focal_point), np.array(c.position)
                shift = (H - fp) * (1 - f)
                shift[2] = 0
                c.focal_point = tuple(fp + shift)
                c.position = tuple(pos + shift)
            c.SetParallelScale(max(ps * f, 3.0))
        elif hit is None:
            c.Dolly(1 / f)
        else:
            H = np.array([hit[0] - self.ox, hit[1] - self.oy, (self.drape([hit[0]], [hit[1]])[0] - self.zref) * self.ve])
            fp, pos = np.array(c.focal_point), np.array(c.position)
            c.focal_point = tuple(H + (fp - H) * f)
            c.position = tuple(H + (pos - H) * f)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # ------------------------------------------------------------------ update from GitHub
    def check_for_update(self):
        from . import updater as U
        box = QtWidgets.QMessageBox
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            info = U.check()
        except U.UpdateError as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            box.information(self, "Check for update", str(e))
            return
        except Exception as e:  # noqa: BLE001
            QtWidgets.QApplication.restoreOverrideCursor()
            box.warning(self, "Check for update", f"Could not check for an update.\n\n{e}")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        cur, new = info["current"], info["available"]
        if not info["newer"]:
            box.information(self, "Check for update", f"Cutview is up to date.\n\nThis one: {cur}\nOn GitHub: {new}")
            return
        if info["needs_rebuild"]:
            box.information(self, "Check for update",
                            f"Version {new} is out, but it needs a full rebuild (new Python parts).\n\n"
                            "Double-click build_windows.bat once to get it.")
            return
        if box.question(self, "Check for update",
                        f"A newer Cutview is ready.\n\nThis one: {cur}\nNew: {new}\n\nInstall it?",
                        box.Yes | box.No, box.Yes) != box.Yes:
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ver = U.download_and_install(info)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QApplication.restoreOverrideCursor()
            box.warning(self, "Check for update", f"The update did not install. Nothing was changed.\n\n{e}")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        if box.question(self, "Check for update", f"Version {ver} is installed.\n\nRestart Cutview now?",
                        box.Yes | box.No, box.Yes) == box.Yes:
            prog, args = U.restart_command()
            if QtCore.QProcess.startDetached(prog, args):
                self.close()
                QtWidgets.QApplication.quit()
            else:
                box.information(self, "Check for update", "Close Cutview and open it again to use the new version.")

    # ------------------------------------------------------------------ menu actions
    def open_menu(self):
        p = self.menu_btn.mapToGlobal(QtCore.QPoint(0, self.menu_btn.height() + 4))
        self.menu.move(p)
        self.menu.show()

    def set_hover(self, on):
        self.hover_on = on
        if not on:
            self.tip.hide()
            self.status.setText("")
            if hasattr(self, "profile"):
                self.profile.set_mark(None)
                self.set_marker(None)

    def set_profile_visible(self, on):
        self.profile.setVisible(on)
        if not on:
            self.set_marker(None)

    def set_ve(self, ve):
        self.ve = ve
        for a in self.actors.values():
            a.SetScale(1, 1, ve)
        self.terrain.set_ve(ve)
        self.update_labels()
        if self.marker_xy is not None:
            self.set_marker(self.marker_xy)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def set_scraper(self, ft):
        self.busy(True)
        self.field.set_scraper(ft)
        self.field.save_user()
        self.after_field_change()
        if self.selected is not None:
            self.profile.show_ditch(self.selected)
        self.busy(False)

    def busy(self, on):
        if on:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            QtWidgets.QApplication.processEvents()
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------------ layers / puddles
    def layer_changed(self, k):
        """Layer on/off and opacity: only shader numbers and actor visibility change. Instant."""
        f = self.field
        f.on[k] = self.layer_cb[k].isChecked()
        f.opac[k] = self.layer_sl[k].value() / 100
        if k == "cut":
            f.on["wash"] = f.on["cut"]
            f.opac["wash"] = 0.32 * f.opac["cut"]
        self.apply_raster_layers()
        self.apply_line_layers()
        if k == "cut":
            self.update_labels()
        self.plotter.render()

    def elev_scale_changed(self, name):
        self.field.elev_scale = name
        self.terrain.set_elev_cmap(ELEV_SCALES.get(name, "turbo"))
        self.update_elev_legend()
        self.plotter.render()

    def update_elev_legend(self):
        f = self.field
        self.elev_legend.setText(f"Low {f.zlo * D.M2FT:,.1f} ft → high {f.zhi * D.M2FT:,.1f} ft")

    def puddle_labels(self):
        self.pud_depth_lab.setText(f"{self.pud_depth.value() / 2:g} in")
        self.pud_size_lab.setText(f"{self.pud_size.value() * 250:,} sq ft")

    def puddle_changed(self):
        self.puddle_labels()
        self._pud_timer.start()

    def _apply_puddles(self):
        bb = self.field.set_puddles(self.pud_depth.value() / 2, self.pud_size.value() * 250)
        if bb is not None:
            self.terrain.refresh_dyn([bb])
            self.plotter.render()

    # ------------------------------------------------------------------ hover / click
    def hover_request(self, x, y):
        self._hover_pos = (x, y)
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _do_hover(self):
        if self._hover_pos is None:
            return
        self.hover_at(*self._hover_pos)

    def hover_at(self, px, py, global_pos=None):
        """Mouse over the map.
        Hover height ON: live feet near the cursor (and in the status bar).
        Hover height OFF: no height readout, but the map <-> profile link still works (profile mark + cut)."""
        hit = self.pick(px, py)
        if hit is None:
            self.tip.hide()
            if self.hover_on:
                self.status.setText("")
            return
        X, Y = hit
        if global_pos is None:
            global_pos = QtGui.QCursor.pos()
        if self.mode == "draw":
            self.hover_draw(X, Y, global_pos)
            return
        d = self.field.ditch_at(X, Y, prefer=self.selected)
        k = None
        if d is not None and d is self.selected and self.mode == "look" and self.profile.isVisible():
            k, _ = self.field.station_at(d, X, Y)
            self.profile.set_mark(k)
            self.set_marker((d.x[k], d.y[k]))
        elif self.marker_xy is not None and self.mode == "look":
            self.profile.set_mark(None)
            self.set_marker(None)
        if not self.hover_on:          # Hover height OFF: no height readout near the cursor
            self.tip.hide()
            return
        h = self.field.height_8cm(X, Y)
        if not np.isfinite(h):
            self.tip.hide()
            self.status.setText("No map data here.")
            return
        lines = [f"<b style='font-size:15px'>{h * D.M2FT:,.2f} ft</b>"]
        if d is not None:
            kk = k if k is not None else self.field.station_at(d, X, Y)[0]
            cut = max(d.zg[kk] - d.inv[kk], 0) * D.M2FT
            lines.append(f"<span style='color:#1f5fbf'><b>On {d.name}</b></span> &nbsp;{d.s[kk] * D.M2FT:,.0f} ft along"
                         f" &nbsp;<b>Cut {cut:.2f} ft</b>")
            lines.append(f"Ground {d.zg[kk] * D.M2FT:,.2f} ft &nbsp;·&nbsp; Bottom {d.inv[kk] * D.M2FT:,.2f} ft")
        self.show_tip("<br>".join(lines), global_pos)
        self.status.setText(f"Height here: {h * D.M2FT:,.2f} ft ({h:,.3f} m)  —  {self.field.height_word}. "
                            f"Use differences.")

    def show_tip(self, html, global_pos):
        self.tip.setText(html)
        self.tip.adjustSize()
        self.tip.move(global_pos + QtCore.QPoint(18, 16))
        self.tip.show()

    def snap_tol(self, x, y):
        return float(np.clip(10 * self.m_per_px(x, y), 2.5, 15.0))

    def hover_draw(self, X, Y, global_pos):
        """While drawing: show where a click would join an existing ditch (light snap)."""
        snap = self.field.snap_target(X, Y, exclude=self.draw_ditch, tol=self.snap_tol(X, Y))
        if snap is None:
            self._point_actor("snap", None, JOIN_RGB, 20)
            if self.hover_on:
                h = self.field.height_8cm(X, Y)
                if np.isfinite(h):
                    self.show_tip(f"<b style='font-size:15px'>{h * D.M2FT:,.2f} ft</b>", global_pos)
                    return
            self.tip.hide()
            return
        sx, sy, name = snap
        self._point_actor("snap", (sx, sy), JOIN_RGB, 20)
        who = self.field.drain_short if name == WEST else name
        self.show_tip(f"<b>Joins {who}</b><br>End here: the bottom meets {who}’s bottom", global_pos)

    def _point_actor(self, key, xy, color, size):
        """One movable dot (profile mark / snap ring). Moving it only changes a point, then one coalesced render."""
        a = self.actors.get(key)
        if xy is None:
            if a is not None and a.GetVisibility():
                a.VisibilityOff()
                self.render_soon()
            return
        z = self.drape([xy[0]], [xy[1]])[0] + LIFT * 3
        P = self.local([xy[0]], [xy[1]], [z])
        if a is None:
            self._set_actor(key, pv.PolyData(P), color=color, point_size=size, render_points_as_spheres=True)
        else:
            pd = a.GetMapper().GetInput()
            pts = pd.GetPoints()
            pts.SetPoint(0, *P[0])
            pts.Modified()
            pd.Modified()
            a.VisibilityOn()
        self.render_soon()

    def render_soon(self):
        if not self._render_timer.isActive():
            self._render_timer.start()

    def set_marker(self, xy):
        self.marker_xy = xy
        self._point_actor("marker", xy, (0.12, 0.37, 0.75), 18)

    def profile_hover(self, s_m):
        d = self.profile.d
        if d is None or s_m < 0:
            return
        k = int(np.clip(np.searchsorted(d.s, s_m), 0, len(d.s) - 1))
        self.profile.set_mark(k)
        self.set_marker((d.x[k], d.y[k]))

    def map_click(self, px, py):
        hit = self.pick(px, py)
        if hit is None:
            return
        X, Y = hit
        if self.mode == "draw":
            snap = self.field.snap_target(X, Y, exclude=self.draw_ditch, tol=self.snap_tol(X, Y))
            if snap is not None:
                X, Y, name = snap
                self.add_draw_point(X, Y, name)
            else:
                self.add_draw_point(X, Y)
            return
        if self.mode == "edit":
            self.edit_insert(X, Y)
            return
        d = self.field.ditch_at(X, Y, prefer=self.selected) or self.label_hit(px, py)
        if d is not self.selected:
            self.select(d)
        h = self.field.height_8cm(X, Y)
        if np.isfinite(h):
            self.status.setText(f"Clicked: {h * D.M2FT:,.2f} ft ({h:,.3f} m)  —  {self.field.height_word}. "
                                f"Use differences.")

    def label_hit(self, px, py, tol=28):
        """The ditch whose D# label is under the screen point (labels sit at each ditch's middle)."""
        if not self.field.on.get("cut"):
            return None
        best, bd = None, tol
        for d in self.field.ditches:
            if not hasattr(d, "x") or not len(d.x):
                continue
            k = len(d.x) // 2
            dx, dy = self.world_to_display(d.x[k], d.y[k])
            dd = math.hypot(dx - px, dy - py)
            if dd < bd:
                best, bd = d, dd
        return best

    def map_right_click(self, px, py):
        if self.mode == "edit":
            v = self.vertex_hit(px, py, force=True)
            if v is not None:
                self.remove_vertex(v)
        elif self.mode == "draw":
            self.undo_point()

    def remove_vertex(self, v):
        """Edit mode: take one dot out of the path (right-click, or a long press on a touchpad / screen)."""
        if self.mode != "edit" or self.edit_verts is None or len(self.edit_verts) <= 2:
            return
        last = v == len(self.edit_verts) - 1
        self.edit_verts = np.delete(self.edit_verts, v, axis=0)
        self.commit_edit(None if last else False)

    # ------------------------------------------------------------------ selection / settings
    def select(self, d):
        if self.mode == "edit":
            self.finish_edit()
        if d is not self.selected:
            self.edit_hist = []
        self.selected = d
        self.profile.show_ditch(d)
        self.set_marker(None)
        self.update_selected_line()
        self.update_side()
        self.plotter.render()

    def refresh_ditch_list(self):
        """Every ditch: tap a row to pick it; drawn / suggested ones have a trash button (Delete, Yes / No)."""
        rows = [d for d in self.field.ditches if getattr(d, "nums", None)]
        sig = tuple((d.name, d.kind, round(d.nums.get("length_ft", 0)), round(d.nums.get("volume_yd3", 0)),
                     d is self.selected) for d in rows)
        if sig == self._ditch_list_sig:
            return
        self._ditch_list_sig = sig
        lay = self.ditch_list_lay
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        rank = {"plan": 0, "new": 1, "suggested": 2}

        def key(d):
            n = "".join(ch for ch in d.name if ch.isdigit())
            return rank.get(d.kind, 3), d.name.rstrip("0123456789"), int(n) if n else 0, d.name
        for d in sorted(rows, key=key):
            row = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(4)
            extra = {"plan": "plan", "suggested": "suggested"}.get(d.kind, "")
            b = QtWidgets.QPushButton(f"{d.name}    {d.nums.get('length_ft', 0):,.0f} ft · "
                                      f"{d.nums.get('volume_yd3', 0):,.0f} yd³" + (f"   ({extra})" if extra else ""))
            b.setObjectName("ditchrow")
            b.setProperty("sel", d is self.selected)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, dd=d: self.select(dd))
            h.addWidget(b, 1)
            if d.kind in ("new", "suggested"):
                t = QtWidgets.QToolButton()
                t.setText("🗑")
                t.setObjectName("trash")
                t.setToolTip(f"Delete {d.name}")
                t.setFocusPolicy(Qt.NoFocus)
                t.clicked.connect(lambda _=False, dd=d: self.delete_ditch(dd))
                h.addWidget(t)
            lay.addWidget(row)

    def update_side(self):
        f = self.field
        self.refresh_ditch_list()
        d = self.draw_ditch if self.mode == "draw" else self.selected
        if self.mode == "draw":
            self.ditch_stack.setCurrentIndex(1)
            self.save_btn.setEnabled(len(self.draw_pts) >= 2)
        elif d is None:
            self.ditch_stack.setCurrentIndex(0)
        else:
            self.ditch_stack.setCurrentIndex(2)
            self.name_edit.setText(d.name)
            for k, sp in self.spins.items():
                sp.blockSignals(True)
                sp.setValue(getattr(d.settings, k))
                sp.blockSignals(False)
            sug = d.kind == "suggested"
            self.keep_row.setVisible(sug)
            self.sug_note.setVisible(bool(d.suggested))
            self.sug_note.setText("Suggested by Cutview (least dirt)." if sug else
                                  "Kept from Suggest ditch (worked out by Cutview). Yours now.")
            self.plan_btn.setVisible(d.kind == "plan")
            self.plan_btn.setEnabled(d.kind == "plan" and (d.redesigned or d.settings.slope_deg != d.plan_settings.slope_deg))
            editing = self.mode == "edit"
            self.del_btn.setVisible(d.kind in ("new", "suggested") and not editing)
            self.rev_btn.setVisible(d.kind in ("new", "suggested") or d.redesigned)
            self.edit_btn.setText("Done" if editing else "Edit")
            self.cancel_edit_btn.setVisible(editing)
            self.drag_row.setVisible(editing)
            self.drag_hint.setVisible(not editing)
            self.edit_hint.setVisible(editing)
            self.undo_edit_btn.setVisible(self.mode == "edit" or bool(self.edit_hist))
            self.undo_edit_btn.setEnabled(bool(self.edit_hist))
        if d is not None and d.nums:
            n = d.nums
            src = self.source_text(d)
            self.nums.setText(
                f"<table width='100%' cellspacing='6'>"
                f"<tr><td class=k>Length</td><td><b>{n['length_ft']:,.0f} ft</b></td>"
                f"<td class=k>Grade</td><td><b>{n['grade_avg_pct']:.3f}%</b></td></tr>"
                f"<tr><td class=k>Max cut</td><td><b>{n['max_cut_ft']:.2f} ft</b></td>"
                f"<td class=k>Dirt</td><td><b>{n['volume_yd3']:,.{1 if n.get('source') == 'plan table' else 0}f} yd³</b>"
                f"</td></tr>"
                f"<tr><td colspan=4 style='color:#777;font-size:11px'>{src} "
                f"Top width at max cut {n['top_width_max_ft']:.0f} ft.</td></tr></table>")
            w = []
            if d.as_planned and d.outlet:
                out = f.outlet_bottom(d, d.x[-1], d.y[-1])
                if out is not None and d.inv[-1] < out[1] - 0.01:
                    w.append(f"Ends {(out[1] - d.inv[-1]) * D.M2FT:.2f} ft below {out[0]}’s bottom because "
                             f"{out[0]} was changed. Change {d.name} too, or put {out[0]} back to plan.")
            j = d.join
            if j is not None:
                who = self.field.drain_short if j["name"] == WEST else j["name"]
                if j["ok"]:
                    w.append(f"<span style='color:#1d5a2c'>Outlet meets {who}’s bottom.</span>")
                else:
                    w.append(f"Can’t do both: to drain into {who}’s bottom at {d.settings.min_grade_pct:.2f}% "
                             f"min grade, {j['short_ft']:,.0f} ft is shallower than min depth "
                             f"(from {j['first_ft']:,.0f} ft along). The ground there is too low.")
            if n.get("too_deep_ft", 0) > 0.5:
                w.append(f"Deeper than max depth for {n['too_deep_ft']:,.0f} ft to keep the min grade.")
            if d.kind in ("new", "suggested") and n.get("uphill"):
                w.append("Ground is higher at the last point. Water runs first point → last point; "
                         "use Reverse flow if that is backwards.")
            self.warn.setText("<br>".join(w))
        else:
            self.nums.setText("")
            self.warn.setText("")
        self.nums.setVisible(bool(d is not None and d.nums))
        self.update_suggestions()
        if f.all_as_planned():
            self.totals.setText(f"All ditches: {len(f.ditches)} · {PLAN_TOTAL_FT:,.0f} ft · "
                                f"{PLAN_TOTAL_YD3:,.0f} yd³ (plan table)")
        elif not f.ditches:
            self.totals.setText("No ditches yet. Menu → Start new ditch, or Suggest ditch.")
        else:
            if self._total_yd3 is None:
                self._total_yd3 = f.total_union_yd3()
            L = sum(x.nums.get("length_ft", 0) for x in f.ditches)
            self.totals.setText(f"All ditches: {len(f.ditches)} · {L:,.0f} ft · {self._total_yd3:,.0f} yd³ "
                                f"(Cutview, overlaps once)")

    def source_text(self, d):
        n = d.nums
        src = n.get("source")
        if src == "plan table":
            return f"{d.name}: from the plan table."
        if src == "plan+cutview":
            return (f"{d.name}: length, grade, max cut from the plan table. Dirt worked out by Cutview for "
                    f"{d.settings.bottom_ft:g} ft scraper, {d.settings.slope_deg:g}° sides.")
        if d.kind == "plan":
            t = f"{d.name} (changed): worked out by Cutview, not the plan table."
            if d.path_changed:
                t += " Length is measured along the line on the map."
            return t
        if d.kind == "suggested":
            i = d.suggest_info
            t = f"{d.name}: worked out by Cutview (Suggest ditch, least dirt)."
            if i.get("next_best_yd3") is not None:
                t += f" The next best route tried adds {i['next_best_yd3'] - i['extra_yd3']:,.0f} yd³ more."
            return t
        return f"{d.name}: worked out by Cutview."

    def rename(self):
        d = self.selected
        t = self.name_edit.text().strip()
        if d is None or not t or t == d.name:
            return
        d.name = t
        self.field.save_user()
        self.profile.show_ditch(d)
        self.update_labels()
        self.update_side()
        self.plotter.render()

    def settings_changed(self):
        self._settings_timer.start()

    def _apply_settings(self):
        d = self.selected
        if d is None:
            return
        old = d.settings
        new = old.copy()
        for k, sp in self.spins.items():
            setattr(new, k, sp.value())
        if new == old:
            return
        design_keys = ("min_grade_pct", "min_depth_ft", "opt_depth_ft", "max_depth_ft")
        if d.kind == "plan" and any(getattr(new, k) != getattr(old, k) for k in design_keys):
            d.redesigned = True
        d.settings = new
        self.recompute(d)

    def recompute(self, d):
        self.busy(True)
        old_bb = d.bbox
        self.field.set_ditch(d, old_bb)
        self.field.save_user()
        self.after_field_change()
        if self.selected is d:
            self.profile.show_ditch(d)
        self.busy(False)

    def back_to_plan(self):
        d = self.selected
        if d is None or d.kind != "plan":
            return
        d.reset_to_plan()
        self.recompute(d)

    def reverse(self):
        d = self.selected
        if d is None:
            return
        d.verts = d.verts[::-1].copy()
        if d.kind == "plan":
            d.redesigned = True
        self.recompute(d)

    def confirm(self, title, text):
        return QtWidgets.QMessageBox.question(self, title, text) == QtWidgets.QMessageBox.Yes

    def delete_ditch(self, d=None):
        """Delete a drawn or suggested ditch (Yes / No first). Plan ditches stay: the plan files are read only."""
        d = d or self.selected
        if self.mode != "look" or d is None or d.kind not in ("new", "suggested"):
            return
        if not self.confirm("Delete ditch", f"Delete {d.name}?"):
            return
        self.deleted.append((d, self.field.ditches.index(d), d.kind))
        if self.selected is d:
            self.selected = None
            self.profile.show_ditch(None)
            self.set_marker(None)
        self.field.remove_ditch(d)
        self.field.save_user()
        self.after_field_change()
        self.update_labels()
        self.update_selected_line()
        self.plotter.render()

    def undo_delete(self):
        if not self.deleted:
            return False
        d, i, kind = self.deleted.pop()
        d.kind = kind
        self.field.ditches.insert(min(i, len(self.field.ditches)), d)
        if kind == "suggested" and d not in self.suggestions:
            self.suggestions.append(d)
        self.recompute(d)
        self.update_labels()
        self.select(d)
        return True

    def undo_any(self):
        """Ctrl+Z: last point while drawing, last edit while editing, else the last delete (or last edit)."""
        if self.mode == "draw":
            self.undo_point()
        elif self.mode == "edit":
            self.undo_edit()
        elif not self.undo_delete():
            self.undo_edit()

    # ------------------------------------------------------------------ new ditch (path)
    def start_new_ditch(self):
        if self.mode == "edit":
            self.finish_edit()
        self.mode = "draw"
        self.draw_pts = []
        self.draw_snaps = []
        self.draw_ditch = None
        self.selected = None
        self.set_marker(None)
        self.update_selected_line()
        self.profile.show_ditch(None)
        self.update_side()
        self.plotter.render()

    def add_draw_point(self, X, Y, joins=None):
        """One click of the path. `joins` = name of the ditch (or existing drain) this point was snapped onto."""
        self.draw_pts.append((X, Y))
        self.draw_snaps.append(joins)
        self.update_draw_actors()
        self.update_draw_preview()

    def undo_point(self):
        if self.mode in ("edit", "look"):
            self.undo_edit()
            return
        if self.mode != "draw" or not self.draw_pts:
            return
        self.draw_pts.pop()
        self.draw_snaps.pop()
        self.update_draw_actors()
        self.update_draw_preview()

    def update_draw_preview(self):
        f = self.field
        old = self.draw_ditch
        old_bb = old.bbox if old is not None else None
        if old is not None:
            f.ditches.remove(old)
            self.draw_ditch = None
        if len(self.draw_pts) >= 2:
            d = Ditch("New ditch", np.array(self.draw_pts), f.defaults.copy(), "new")
            d.outlet = self.draw_snaps[-1]
            f.ditches.append(d)
            f.set_ditch(d, old_bb)
            self.draw_ditch = d
            self.profile.show_ditch(d)
        else:
            if old_bb:
                f.refresh_region(*old_bb)
            self.profile.show_ditch(None)
        self.after_field_change()

    def cancel_new_ditch(self):
        if self.mode != "draw":
            return
        self.draw_pts = []
        self.draw_snaps = []
        self.update_draw_preview()
        self.mode = "look"
        self._point_actor("snap", None, JOIN_RGB, 20)
        self.tip.hide()
        self.update_draw_actors()
        self.update_side()
        self.plotter.render()

    def save_new_ditch(self, values=None):
        if self.mode != "draw" or self.draw_ditch is None:
            return
        d = self.draw_ditch
        if values is None:
            dlg = SaveDialog(self, self.field.next_name(), self.field.defaults)
            if not dlg.exec():
                return
            values = dlg.values()
        name, st = values
        d.name = name
        d.settings = st
        self.field.defaults = st.copy()
        self.mode = "look"
        self.draw_pts = []
        self.draw_snaps = []
        self.draw_ditch = None
        self._point_actor("snap", None, JOIN_RGB, 20)
        self.tip.hide()
        self.update_draw_actors()
        self.selected = d
        self.recompute(d)
        self.select(d)

    def escape(self):
        if self.mode == "draw":
            self.cancel_new_ditch()
        elif self.mode == "edit":
            self.cancel_edit()

    # ------------------------------------------------------------------ edit path
    def toggle_edit(self):
        if self.mode == "edit":
            self.finish_edit()
        elif self.selected is not None:
            d = self.selected
            self.mode = "edit"
            self.edit_hist = []
            self.edit_start = (d.verts.copy(), d.redesigned, d.path_changed, d.outlet, d.kind)
            self.edit_verts = d.verts.copy()
            self.update_selected_line()
            self.update_side()
            self.plotter.render()

    def finish_edit(self):
        """Done: keep the edited path."""
        self.mode = "look"
        self.edit_verts = None
        self.edit_start = None
        self.update_selected_line()
        self.update_side()
        self.plotter.render()

    def cancel_edit(self):
        """Cancel: put the path back the way it was when Edit was pressed."""
        d, start = self.selected, getattr(self, "edit_start", None)
        changed = start is not None and d is not None and (
            len(start[0]) != len(d.verts) or not np.allclose(start[0], d.verts) or start[4] != d.kind)
        if changed:
            d.verts, d.redesigned, d.path_changed, d.outlet, d.kind = start[0].copy(), *start[1:]
            if d.kind == "suggested" and d not in self.suggestions:
                self.suggestions.append(d)
        self.mode = "look"
        self.edit_verts = None
        self.edit_start = None
        self.edit_hist = []
        if changed:
            self.set_marker(None)
            self.recompute(d)
            self.profile.show_ditch(d)
            self.update_labels()
        self.update_selected_line()
        self.update_side()
        self.plotter.render()

    def vertex_hit(self, px, py, force=False):
        if self.mode != "edit" or self.edit_verts is None:
            return None
        best, bd = None, 12.0
        for i, (x, y) in enumerate(self.edit_verts):
            dx, dy = self.world_to_display(x, y)
            dd = math.hypot(dx - px, dy - py)
            if dd < bd:
                best, bd = i, dd
        return best

    def vertex_drag(self, i, px, py):
        hit = self.pick(px, py)
        if hit is None:
            return
        self.edit_verts[i] = hit
        self.update_selected_line()
        self.plotter.render()

    def vertex_drop(self, i, px, py):
        hit = self.pick(px, py)
        outlet = False
        if hit is not None:
            self.edit_verts[i] = hit
            if i == len(self.edit_verts) - 1:       # the outlet end: light snap onto a ditch / the west drain
                snap = self.field.snap_target(hit[0], hit[1], exclude=self.selected, tol=self.snap_tol(*hit))
                self.edit_verts[i] = snap[:2] if snap else hit
                outlet = snap[2] if snap else None
        self.commit_edit(outlet)

    def edit_insert(self, X, Y):
        v = self.edit_verts
        best, bd, bt = None, 8.0, 0
        for k in range(len(v) - 1):
            A, B = v[k], v[k + 1]
            AB = B - A
            L2 = float(AB @ AB) or 1e-9
            t = float(np.clip(((X - A[0]) * AB[0] + (Y - A[1]) * AB[1]) / L2, 0, 1))
            dist = math.hypot(X - (A[0] + t * AB[0]), Y - (A[1] + t * AB[1]))
            if dist < bd:
                best, bd = k, dist
        if best is None:
            return
        self.edit_verts = np.insert(v, best + 1, [X, Y], axis=0)
        self.commit_edit()

    def commit_edit(self, outlet=False):
        """Apply the edited path. `outlet` = new outlet name (or None); False keeps the old one."""
        d = self.selected
        self.edit_hist.append((d.verts.copy(), d.redesigned, d.path_changed, d.outlet))
        d.verts = self.edit_verts.copy()
        if d.kind == "suggested":
            d.kind = "new"                  # edited by hand: his ditch now, saved in my_ditches
            self.update_labels()
        if outlet is not False:
            d.outlet = outlet
        if d.kind == "plan":
            d.redesigned = True
            d.path_changed = True
        self.set_marker(None)
        self.recompute(d)
        self.profile.show_ditch(d)
        self.update_selected_line()
        self.plotter.render()


    def undo_edit(self):
        """Undo the last path edit (move / add / remove a dot)."""
        d = self.selected
        if self.mode not in ("edit", "look") or d is None or not self.edit_hist:
            return
        verts, red, pch, outlet = self.edit_hist.pop()
        d.verts, d.redesigned, d.path_changed, d.outlet = verts.copy(), red, pch, outlet
        if self.mode == "edit":
            self.edit_verts = verts.copy()
        self.set_marker(None)
        self.recompute(d)
        self.profile.show_ditch(d)
        self.update_selected_line()
        self.update_side()
        self.plotter.render()



    # ------------------------------------------------------------------ drag the line
    def line_hit(self, px, py):
        """Pressing on the picked ditch's line in Edit mode: world point grabbed, else None.
        Outside Edit nothing on the map can be dragged."""
        d = self.selected
        if d is None or self.mode != "edit" or not hasattr(d, "x"):
            return None
        hit = self.pick(px, py)
        if hit is None:
            return None
        verts = self.edit_verts if (self.mode == "edit" and self.edit_verts is not None) else d.verts
        line = np.c_[d.x, d.y] if (self.mode == "look" and d.as_planned) else verts
        _, off = D.project_on_path(line, *hit)
        tol = max(10 * self.m_per_px(*hit), d.settings.half_bottom_m + 0.5)
        return hit if off <= tol else None

    def line_drag_start(self, grab):
        d = self.selected
        base = self.edit_verts if (self.mode == "edit" and self.edit_verts is not None) else d.verts
        self.drag = dict(grab=np.array(grab), verts=np.array(base, "f8"),
                         mode="whole" if self.drag_mode.currentIndex() == 1 else "stretch")
        self.tip.hide()
        self.set_marker(None)

    def line_drag_move(self, px, py):
        if self.drag is None:
            return
        hit = self.pick(px, py)
        if hit is None:
            return
        g = self.drag
        nv, _ = D.drag_path(g["verts"], g["grab"], np.array(hit) - g["grab"], g["mode"])
        g["now"] = nv
        self._set_actor("sel", self.lines3d(dashify(nv, 2.5, 5), LIFT * 1.5), color=(1.0, 0.95, 0.55), line_width=2.0)
        self._set_actor("drag", self.lines3d([nv], LIFT * 1.6), color=(1.0, 0.6, 0.1), line_width=2.5)
        self.render_soon()

    def line_drag_drop(self, px, py):
        """Let go: the dragged path becomes the ditch path and everything recalculates."""
        g, self.drag = self.drag, None
        self._set_actor("drag", None)
        if g is None:
            return
        hit = self.pick(px, py)
        if hit is not None:
            nv, w_end = D.drag_path(g["verts"], g["grab"], np.array(hit) - g["grab"], g["mode"])
        elif "now" in g:
            nv, w_end = g["now"], 1.0
        else:
            self.update_selected_line()
            return
        self.apply_drag(nv, w_end)

    def apply_drag(self, nv, w_end=1.0):
        d = self.selected
        outlet = False
        if w_end > 1e-3:            # the outlet end moved: light snap onto a ditch / the drain again
            end = tuple(nv[-1])
            snap = self.field.snap_target(end[0], end[1], exclude=d, tol=self.snap_tol(*end))
            if snap:
                nv = nv.copy()
                nv[-1] = snap[:2]
            outlet = snap[2] if snap else None
        if self.mode == "edit":
            self.edit_verts = np.array(nv)
            self.commit_edit(outlet)
            return
        self.edit_hist.append((d.verts.copy(), d.redesigned, d.path_changed, d.outlet))
        d.verts = np.array(nv)
        if outlet is not False:
            d.outlet = outlet
        if d.kind == "plan":
            d.redesigned = True
            d.path_changed = True
        self.set_marker(None)
        self.recompute(d)
        self.profile.show_ditch(d)
        self.update_selected_line()
        self.update_side()
        self.plotter.render()

    # ------------------------------------------------------------------ Suggest ditch (least dirt)
    def run_suggest(self):
        """Suggest ditches for the puddles at the current sliders. His ditches and the plan are not touched;
        suggestions not kept from an earlier run are replaced."""
        if self.mode == "draw":
            self.cancel_new_ditch()
        elif self.mode == "edit":
            self.finish_edit()
        f = self.field
        old = [d for d in f.ditches if d.kind == "suggested"]
        self.busy(True)
        self.status.setText("Suggest ditch: working out the least-dirt lines …")
        QtWidgets.QApplication.processEvents()
        boxes = [d.bbox for d in old]
        for d in old:
            f.ditches.remove(d)
        if boxes:
            f.refresh_boxes(boxes)
        res = suggest_ditches(f, self.pud_depth.value() / 2, self.pud_size.value() * 250)
        self.suggestions = list(res.ditches)
        self.last_suggest = res
        self.busy(False)
        self.after_field_change([b for b in boxes] + list(f.dirty))
        tot = sum(d.nums["volume_yd3"] for d in res.ditches)
        lines = []
        if res.ditches:
            lines.append(f"<b>{len(res.ditches)} suggested</b> · {tot:,.0f} yd³ in all · {res.seconds:.1f} s")
        else:
            lines.append(f"<b>No new ditch needed</b> for the puddles at {self.pud_depth.value() / 2:g} in / "
                         f"{self.pud_size.value() * 250:,} sq ft. ({res.seconds:.1f} s)")
        extra = []
        if res.n_drained_already:
            extra.append(f"{res.n_drained_already} puddle{'s' if res.n_drained_already != 1 else ''} "
                         f"already drained by the ditches on the map")
        if res.n_at_drain:
            extra.append(f"{res.n_at_drain} already at {f.drain_short or 'the drain'}, no ditch needed")
        if res.n_by_suggestion:
            extra.append(f"{res.n_by_suggestion} already crossed by a ditch")
        if res.n_no_outlet:
            extra.append(f"{res.n_no_outlet} with no outlet that keeps the min grade")
        if res.n_not_tried:
            extra.append(f"{res.n_not_tried} smaller ones not tried")
        if extra:
            lines.append("<span style='color:#555'>" + "; ".join(extra) + ".</span>")
        lines.append("<span style='color:#777'>Worked out by Cutview. Keep or discard each.</span>")
        self.sug_msg.setText("<br>".join(lines))
        self.sug_msg_text = "\n".join(res.lines)
        self.sug_msg.setToolTip(self.sug_msg_text)
        self.sug_box.setVisible(True)
        if res.ditches:
            self.select(res.ditches[0])
        else:
            self.update_side()
        self.status.setText(f"Suggest ditch done in {res.seconds:.1f} s.")
        self.plotter.render()
        return res

    def update_suggestions(self):
        if not hasattr(self, "sug_list"):
            return
        self.suggestions = [d for d in self.suggestions if d in self.field.ditches and d.kind == "suggested"]
        self.sug_list.blockSignals(True)
        self.sug_list.clear()
        for d in self.suggestions:
            n = d.nums
            o = d.outlet
            to = ("→ " + (self.field.drain_short.replace("the ", "", 1) if o == WEST else o)) if o else "→ field edge"
            it = QtWidgets.QListWidgetItem(f"{d.name}   {n['volume_yd3']:,.0f} yd³   {n['length_ft']:,.0f} ft   {to}")
            it.setData(Qt.UserRole, d.name)
            self.sug_list.addItem(it)
            if d is self.selected:
                it.setSelected(True)
        self.sug_list.blockSignals(False)
        has = bool(self.suggestions)
        self.sug_list.setVisible(has)
        self.keep_all_btn.setVisible(has)
        self.discard_all_btn.setVisible(has)

    def suggestion_clicked(self, item):
        name = item.data(Qt.UserRole)
        d = next((x for x in self.suggestions if x.name == name), None)
        if d is not None:
            self.select(d)
            k = len(d.x) // 2
            self.look_at(d.x[k], d.y[k], max(120.0, d.nums["length_ft"] * D.FT2M * 0.9), 45, -15)

    def keep_suggestion(self, d=None):
        d = d or self.selected
        if d is None or d.kind != "suggested":
            return
        d.kind = "new"                      # his ditch now: saved, edit / rename / delete like any other
        self.field.save_user()
        self.update_labels()
        self.update_side()
        self.plotter.render()

    def discard_suggestion(self, d=None):
        d = d or self.selected
        if d is None or d.kind != "suggested":
            return
        if self.selected is d:
            self.selected = None
            self.profile.show_ditch(None)
        self.field.remove_ditch(d)
        self.after_field_change()

    def keep_all_suggestions(self):
        for d in list(self.suggestions):
            d.kind = "new"
        self.field.save_user()
        self.update_labels()
        self.update_side()
        self.plotter.render()

    def discard_all_suggestions(self):
        f = self.field
        boxes = []
        for d in list(self.suggestions):
            if d.kind == "suggested" and d in f.ditches:
                boxes.append(d.bbox)
                f.ditches.remove(d)
                if self.selected is d:
                    self.selected = None
                    self.profile.show_ditch(None)
        for o in f.ditches:
            if o.kind == "suggested" and o.outlet not in {x.name for x in f.ditches} and o.outlet != WEST:
                o.outlet = None
        if boxes:
            f.refresh_boxes(boxes)
        self.after_field_change()

    # ------------------------------------------------------------------ open another field
    def back_to_fields(self):
        """Close this field and show the start screen. A half-drawn new ditch is asked about first."""
        if self.mode == "edit":
            self.finish_edit()
        elif self.mode == "draw":
            if len(self.draw_pts) and not self.confirm("Back to fields", "Throw away the new ditch you are drawing?"):
                return None
            self.cancel_new_ditch()
        from .start import show_start
        st = show_start()
        self.close()
        if self in _WINDOWS:
            _WINDOWS.remove(self)
        self.deleteLater()
        return st

    def open_field_dialog(self):
        dlg = OpenFieldDialog(self, self.field.source)
        if not dlg.exec():
            return
        open_field_window(dlg.result_source, self)


class OpenFieldDialog(QtWidgets.QDialog):
    """Pick a field: Field 1 (built in), a folder, or the files one by one. Plain words, no terminal."""

    def __init__(self, parent, current):
        super().__init__(parent)
        self.setWindowTitle("Open field")
        self.setMinimumWidth(640)
        self.result_source = None
        v = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Field 1 (built in)")
        b1.clicked.connect(self.pick_field1)
        b2 = QtWidgets.QPushButton("Choose a field folder…")
        b2.setObjectName("primary")
        b2.clicked.connect(self.pick_folder)
        top.addWidget(b1)
        top.addWidget(b2)
        v.addLayout(top)
        intro = QtWidgets.QLabel("Or pick the files one by one. Only the elevation file is needed.")
        intro.setObjectName("sub")
        v.addWidget(intro)
        g = QtWidgets.QGridLayout()
        self.paths = {}
        rows = (("dtm", "Elevation (DTM / DSM .tif)", "GeoTIFF (*.tif *.tiff)"),
                ("ortho", "Ortho photo (optional)", "GeoTIFF (*.tif *.tiff)"),
                ("boundary", "Field boundary (optional)", "Map shapes (*.gpkg *.shp *.kml *.geojson)"),
                ("drain", "Existing drain (optional)", "Map lines (*.gpkg *.shp *.kml *.geojson)"))
        for i, (k, label, filt) in enumerate(rows):
            g.addWidget(QtWidgets.QLabel(f"<b>{label}</b>" if k == "dtm" else label), i, 0)
            e = QtWidgets.QLineEdit()
            e.setReadOnly(True)
            e.setPlaceholderText("not picked")
            g.addWidget(e, i, 1)
            b = QtWidgets.QPushButton("Browse…")
            b.clicked.connect(lambda _=False, k=k, f=filt: self.browse(k, f))
            g.addWidget(b, i, 2)
            if k != "dtm":
                c = QtWidgets.QPushButton("Clear")
                c.clicked.connect(lambda _=False, k=k: self.set_path(k, None))
                g.addWidget(c, i, 3)
            self.paths[k] = [e, None]
        g.addWidget(QtWidgets.QLabel("Heights in the file are in"), 4, 0)
        self.units = QtWidgets.QComboBox()
        self.units.addItems(["Metres", "Feet"])
        g.addWidget(self.units, 4, 1)
        g.addWidget(QtWidgets.QLabel("Field name"), 5, 0)
        self.name = QtWidgets.QLineEdit()
        g.addWidget(self.name, 5, 1)
        v.addLayout(g)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setObjectName("hint")
        v.addWidget(self.note)
        foot = QtWidgets.QLabel("Files are only read, never changed. Heights are used as they are in the file "
                                "(no shift). See HOW_TO_OPEN.txt.")
        foot.setObjectName("sub")
        foot.setWordWrap(True)
        v.addWidget(foot)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Open | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept_source)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.builtin = False
        if current is not None and not current.builtin:
            self.fill(current)

    def set_path(self, k, val):
        e = self.paths[k][0]
        self.paths[k][1] = val
        if val:
            p, lay = S.split_layer(val)
            e.setText(os.path.basename(p) + (f"   (layer: {lay})" if lay else ""))
            e.setToolTip(p)
        else:
            e.setText("")

    def fill(self, src):
        for k in ("dtm", "ortho", "boundary", "drain"):
            self.set_path(k, getattr(src, k))
        self.units.setCurrentIndex(1 if src.z_units == "ft" else 0)
        self.name.setText(src.name)

    def browse(self, k, filt):
        start = os.path.dirname(S.split_layer(self.paths["dtm"][1])[0]) if self.paths["dtm"][1] else os.path.expanduser("~")
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Pick a file", start, filt + ";;All files (*)")
        if not p:
            return
        if k in ("boundary", "drain") and p.lower().endswith(".gpkg"):
            lay = S.pick_layer(p, k)
            p = f"{p}|{lay}" if lay else p
        self.set_path(k, p)
        if k == "dtm":
            self.units.setCurrentIndex(1 if S.guess_z_units(p) == "ft" else 0)
            if not self.name.text():
                self.name.setText(S.pretty(os.path.basename(os.path.dirname(p))) or "Field")
        self.builtin = False

    def pick_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose the field folder", os.path.expanduser("~"))
        if not d:
            return
        if os.path.realpath(d) == os.path.realpath(S.DATA):
            self.pick_field1()
            return
        self.show_found(S.detect_folder(d))

    def show_found(self, src):
        self.fill(src)
        found = [lab for k, lab in (("dtm", "elevation"), ("ortho", "ortho photo"), ("boundary", "boundary"),
                                    ("drain", "existing drain")) if getattr(src, k)]
        msg = ("Found: " + ", ".join(found) + ". Check them, then Open.") if src.dtm else \
            "No elevation GeoTIFF found in that folder. Pick it with Browse."
        if src.dtm and not src.ortho:
            msg += " No ortho photo found next to it: pick one with Browse, or Open without it."
        self.note.setText(msg)
        self.builtin = False

    def pick_field1(self):
        self.result_source = S.FieldSource.field1()
        self.accept()

    def accept_source(self):
        dtm = self.paths["dtm"][1]
        if not dtm:
            self.note.setText("Pick the elevation file first (a DTM or DSM GeoTIFF).")
            return
        name = self.name.text().strip() or S.pretty(os.path.splitext(os.path.basename(dtm))[0]) or "Field"
        self.result_source = S.FieldSource(name, dtm, self.paths["ortho"][1], self.paths["boundary"][1],
                                           self.paths["drain"][1], "ft" if self.units.currentIndex() == 1 else "m")
        self.accept()


_WINDOWS = []


def open_field_window(src, old=None, show_notes=True):
    """Open a field in a new window (the old one closes). Plain message if it can not be opened."""
    busy = QtWidgets.QLabel(f"Cutview\n\nOpening {src.name} …")
    busy.setWindowFlags(Qt.SplashScreen | Qt.FramelessWindowHint)
    busy.setAlignment(Qt.AlignCenter)
    busy.setStyleSheet("background:#2b2f36;color:white;font-size:18px;padding:30px;border:3px solid #9b1c1c;")
    busy.resize(460, 220)
    busy.show()
    QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
    QtWidgets.QApplication.processEvents()
    try:
        field = Field(source=src, user_file=S.user_file_for(src))
    except S.FieldOpenError as e:
        QtWidgets.QApplication.restoreOverrideCursor()
        busy.close()
        QtWidgets.QMessageBox.warning(old, "Can’t open this field", str(e))
        return None
    except Exception as e:  # noqa: BLE001
        QtWidgets.QApplication.restoreOverrideCursor()
        busy.close()
        QtWidgets.QMessageBox.warning(old, "Can’t open this field",
                                      f"Cutview could not open {src.name}.\n\n{type(e).__name__}: {e}")
        return None
    win = MainWindow(field)
    fit_to_screen(win)
    S.save_last_field(src)
    if old is not None:
        geo_max = old.isMaximized() or not isinstance(old, MainWindow)
        old.close()
        if old in _WINDOWS:
            _WINDOWS.remove(old)
        old.deleteLater()
    else:
        geo_max = True
    _WINDOWS.append(win)
    win.showMaximized() if geo_max else win.show()
    QtWidgets.QApplication.restoreOverrideCursor()
    busy.close()
    if show_notes and field.notes:
        QtWidgets.QMessageBox.information(win, f"Opened {field.name}", "\n\n".join(field.notes))
    return win


class SaveDialog(QtWidgets.QDialog):
    def __init__(self, parent, name, defaults: D.DitchSettings):
        super().__init__(parent)
        self.setWindowTitle("Save new ditch")
        f = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit(name)
        f.addRow("Name", self.name)
        self.sp = {}
        for key, label, lo, hi, step, dec, suf in (
                ("slope_deg", "Side slope", 1, 45, 0.5, 1, "°"),
                ("min_grade_pct", "Min grade", 0.0, 5, 0.01, 2, " %"),
                ("min_depth_ft", "Min depth", 0, 10, 0.05, 2, " ft"),
                ("opt_depth_ft", "Optimal depth", 0, 10, 0.05, 2, " ft"),
                ("max_depth_ft", "Max depth", 0, 15, 0.1, 2, " ft")):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setSuffix(suf)
            s.setValue(getattr(defaults, key))
            f.addRow(label, s)
            self.sp[key] = s
        note = QtWidgets.QLabel("Depths are Cutview starting values.")
        note.setObjectName("sub")
        f.addRow(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.defaults = defaults

    def values(self):
        st = self.defaults.copy()
        for k, s in self.sp.items():
            setattr(st, k, s.value())
        return (self.name.text().strip() or "New ditch"), st


STYLE = """
QWidget { font-size: 10pt; }
QLabel, QCheckBox, QRadioButton, QGroupBox { color: #222; }
QPushButton, QToolButton { color: #222; }
QPushButton:disabled, QToolButton:disabled, QCheckBox:disabled, QLabel:disabled { color: #8a8a8a; }
#side { background: #f6f6f4; }
#h { font-size: 15px; font-weight: bold; margin-top: 10px; color: #222; }
QPushButton#sechead { font-size: 15px; font-weight: bold; color: #222; text-align: left; border: none;
    border-bottom: 1px solid #c8c8c8; padding: 6px 2px 3px 0px; margin-top: 6px; background: transparent; }
QPushButton#sechead:hover { color: #1f5fbf; }
QPushButton#sechead:checked, QPushButton#sechead:pressed { background: transparent; border: none; border-bottom: 1px solid #c8c8c8; }
#sub { color: #666; font-size: 11px; }
#pct { color: #666; font-size: 11px; }
#val { font-weight: bold; }
#hint { color: #8a4b00; font-size: 12px; }
#warn { color: #b03a2e; font-size: 12px; }
#nums { background: white; border: 1px solid #ddd; border-radius: 6px; padding: 4px; font-size: 14px; }
#menubtn { background: white; color: #222; border: 1px solid #888; border-radius: 6px; padding: 8px 14px;
           font-size: 15px; font-weight: bold; margin: 12px; }
#ditchrow { text-align: left; padding: 4px 6px; border: 0; border-radius: 4px; background: transparent; }
#ditchrow:hover { background: #eef3fb; }
#ditchrow[sel="true"] { background: #fff3b0; font-weight: bold; }
#trash { background: white; border: 1px solid #ccc; border-radius: 4px; padding: 2px 6px; font-size: 14px; }
#trash:hover { background: #fbe3e0; }
#menupop { background: white; border: 1px solid #888; border-radius: 6px; }
#menurow { border-bottom: 1px solid #eee; }
#bigitem { text-align: left; background: #e6f2e8; color: #1d5a2c; font-weight: bold; padding: 8px; border: 0;
           border-radius: 4px; }
#primary { background: #1f5fbf; color: white; font-weight: bold; padding: 7px; border-radius: 4px; }
#primary:disabled { background: #9db5d8; }
#tip { background: white; border: 1px solid #1f5fbf; border-radius: 4px; padding: 5px 8px; color: #123; }
#profile { background: #f7f5f0; border-top: 1px solid #ccc; }
#profhead { color: #222; font-size: 13px; }
#status { font-size: 13px; }
#sugmsg { font-size: 12px; color: #222; }
#suglist { font-size: 13px; background: white; }
"""


def light_theme(app):
    """Always light with dark text, whatever the Windows / desktop colour mode says."""
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except AttributeError:
        pass
    app.setStyle("Fusion")
    P = QtGui.QPalette
    c = QtGui.QColor
    pal = P()
    for role, col in ((P.Window, "#f6f6f4"), (P.WindowText, "#222222"), (P.Base, "#ffffff"),
                      (P.AlternateBase, "#f0f0ee"), (P.Text, "#222222"), (P.Button, "#f0f0ee"),
                      (P.ButtonText, "#222222"), (P.BrightText, "#b03a2e"), (P.ToolTipBase, "#ffffff"),
                      (P.ToolTipText, "#222222"), (P.PlaceholderText, "#777777"), (P.Highlight, "#1f5fbf"),
                      (P.HighlightedText, "#ffffff"), (P.Link, "#1f5fbf"), (P.Light, "#ffffff"),
                      (P.Midlight, "#e4e4e2"), (P.Mid, "#b8b8b6"), (P.Dark, "#8a8a88"), (P.Shadow, "#555555")):
        pal.setColor(P.All, role, c(col))
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(P.Disabled, role, c("#8a8a8a"))
    pal.setColor(P.Disabled, P.Base, c("#f0f0ee"))
    app.setPalette(pal)
    f = app.font()
    f.setPointSizeF(10)
    app.setFont(f)


def fit_to_screen(win, w=1920, h=1150):
    scr = win.screen() or QtGui.QGuiApplication.primaryScreen()
    if scr is not None:
        g = scr.availableGeometry()
        w, h = min(w, g.width()), min(h, g.height())
    win.resize(w, h)
    if hasattr(win, "vsplit"):
        win.vsplit.setSizes([int(h * 0.75), int(h * 0.25)])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Cutview")
    ap.add_argument("--shots", help="take the demo screenshots into this folder, then quit")
    ap.add_argument("--shots12", help="take the v1.2 screenshots into this folder, then quit")
    ap.add_argument("--no-user-ditches", action="store_true")
    ap.add_argument("--field1", action="store_true", help="open Field 1 even if another field was opened last")
    a = ap.parse_args(argv)
    QtWidgets.QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("Cutview")
    light_theme(app)
    app.setStyleSheet(STYLE)
    demo = bool(a.shots or a.shots12)
    if not (a.field1 or demo):
        from .start import show_start
        show_start()
        return app.exec()
    src = S.FieldSource.field1()
    splash = QtWidgets.QLabel(f"Cutview\n\nOpening {src.name} …")
    splash.setWindowFlags(Qt.SplashScreen | Qt.FramelessWindowHint)
    splash.setAlignment(Qt.AlignCenter)
    splash.setStyleSheet("background:#2b2f36;color:white;font-size:18px;padding:30px;border:3px solid #9b1c1c;")
    splash.resize(460, 220)
    splash.show()
    app.processEvents()
    user = None if (a.no_user_ditches or demo) else S.user_file_for(src)
    try:
        field = Field(source=src, user_file=user)
    except Exception as e:  # noqa: BLE001  (last field gone or broken: say so, then Field 1)
        if src.builtin:
            raise
        print("could not open the last field:", e, flush=True)
        QtWidgets.QMessageBox.warning(None, "Cutview", f"Could not open {src.name} again:\n\n{e}\n\n"
                                      "Opening Field 1 instead.")
        src = S.FieldSource.field1()
        S.save_last_field(src)
        field = Field(source=src, user_file=None if a.no_user_ditches else S.user_file_for(src))
    win = MainWindow(field)
    _WINDOWS.append(win)
    fit_to_screen(win)
    win.showMaximized()
    splash.close()
    if a.shots:
        from .demo import run_demo
        QtCore.QTimer.singleShot(1500, lambda: run_demo(win, a.shots))
    if a.shots12:
        from .demo12 import run_demo12
        QtCore.QTimer.singleShot(1500, lambda: run_demo12(win, a.shots12))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
