"""Scripted v1.2 screenshots of the running app (no person needed). Started by `--shots12 DIR`; quits when done.

Run with CUTVIEW_USER_DIR set to a temp folder so nothing is saved in my_ditches/ (no suggested ditch and no
"last field" is left behind for a normal Field 1 open). Drags go through the real mouse handler (MapStyle).
"""
import os
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import ditch as D
from . import source as S
from .field import WEST

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_demo12(win0, outdir):
    os.makedirs(outdir, exist_ok=True)
    app = QtWidgets.QApplication.instance()
    st = {"win": win0}
    steps = []
    log = []
    W = lambda: st["win"]
    S_ = lambda fn, name=None, wait=900: steps.append((fn, name, wait))

    def settle():
        w = W()
        w.update_lod(budget=None)
        w.plotter.render()
        app.processEvents()

    def grab(name):
        settle()
        w = W()
        geo = w.frameGeometry()
        pix = QtGui.QGuiApplication.primaryScreen().grabWindow(0, geo.x(), geo.y(), geo.width(), geo.height())
        path = os.path.join(outdir, name)
        pix.save(path)
        print("screenshot", path, flush=True)

    def disp(x, y):
        return W().world_to_display(x, y)

    def mouse(kind, x, y):
        """Real mouse handler path: put the event position on the interactor, call the style."""
        w = W()
        px, py = disp(x, y)
        iren = w.plotter.iren.interactor
        iren.SetEventPosition(int(round(px)), int(round(py)))
        wid = w.plotter.interactor
        QtGui.QCursor.setPos(wid.mapToGlobal(QtCore.QPoint(int(px), int(wid.height() - py))))
        getattr(w.style, kind)()

    # (g) Field 1 puddles at the defaults, as before
    def g():
        w = W()
        w.pud_depth.setValue(4)
        w.pud_size.setValue(10)
        w._apply_puddles()
        w.select(None)
        w.top_view()
        log.append(f"Field 1 puddles at {w.pud_depth.value() / 2:g} in / {w.pud_size.value() * 250} sq ft: "
                   f"{int(w.field.pud_small.sum())} cells of {w.field.pud_cell_m2:.2f} m2")
    S_(g, "g_field1_puddles_2in_2500sqft.png", 2500)

    # (p) puddle fix: the existing drain (already cut) at 2 in / 2,500 sq ft, default view, then the Existing drain toggle on
    def drain_layer(on):
        W().layer_cb["west"].setChecked(on)

    def _mid(xs, ys):
        i = len(xs) // 2
        return float(xs[i]), float(ys[i])

    def _look_west_drain(w):
        f = w.field
        chs = getattr(f, "drain_channels", None) or []
        if chs and len(chs[0].get("lx", ())):
            return _mid(chs[0]["lx"], chs[0]["ly"])
        G = f.grid
        return G.x0 + G.nx * G.res * 0.2, G.y0 - G.ny * G.res * 0.45

    def _look_south(w):
        G = w.field.grid
        return G.x0 + G.nx * G.res * 0.55, G.y0 - G.ny * G.res * 0.88

    def west_cut(on):
        def fn():
            w = W()
            drain_layer(on)
            w.look_at(*_look_west_drain(w), 620, 72, -8)
            f = w.field
            log.append(f"puddle fix: drain layer {'on' if on else 'off'}, {len(f.drain_channels)} drain channels, "
                       f"puddle cells {int(f.pud_small.sum())}")
        return fn
    S_(west_cut(False), "p1_west_cut_default_view_drain_hidden.png", 2500)
    S_(west_cut(True), "p2_west_cut_existing_drain_toggle_on.png", 2500)

    def south_end():
        w = W()
        drain_layer(False)
        w.look_at(*_look_south(w), 170, 62, -8)
    S_(south_end, "p3_south_end_two_spots_still_sitting.png", 2500)

    # (a) Menu with Open field and Suggest ditch
    S_(lambda: (W().home_view(), W().open_menu()), "a_menu_open_field_and_suggest_ditch.png", 1500)
    S_(lambda: W().menu.hide(), None, 300)

    # (b) Suggest ditch on Field 1
    def suggest():
        w = W()
        t = time.time()
        res = w.run_suggest()
        st["res"] = res
        log.append(f"Field 1 Suggest ditch: {len(res.ditches)} suggestions in {res.seconds:.1f} s "
                   f"(button to screen {time.time() - t:.1f} s); plan ditches still there: "
                   f"{sum(d.kind == 'plan' for d in w.field.ditches)}")
        for d in res.ditches:
            n, i = d.nums, d.suggest_info
            log.append(f"  {d.name}: {n['length_ft']:,.0f} ft, {n['volume_yd3']:,.0f} yd3 (adds {i['extra_yd3']:,.0f}), "
                       f"min grade {n['grade_min_pct']:.3f} %, max cut {n['max_cut_ft']:.2f} ft, outlet "
                       f"{d.outlet or 'field edge'}, route {i['route']}, next best "
                       f"{'-' if i['next_best_yd3'] is None else round(i['next_best_yd3'])}")
        for line in res.lines:
            log.append("  skipped: " + line)
        w.select(None)
        w.home_view()
    S_(suggest, "b_field1_after_suggest_ditch.png", 3000)

    def pick_sug():
        res = st["res"]
        joined = [d for d in res.ditches if d.outlet and d.join and d.join.get("ok")]
        d = min(joined or res.ditches, key=lambda d: abs(d.nums["length_ft"] - 700))
        st["sug"] = d
        return d

    # (c) close-up of one suggestion with its profile
    def close():
        w = W()
        d = pick_sug()
        w.select(d)
        k = len(d.x) // 2
        st["k"] = k
        w.look_at(d.x[k], d.y[k], 230, 55, -10)
    S_(close, "c_suggestion_closeup_profile.png", 2500)

    # (d) drag it sideways: before, during, after
    def before():
        w = W()
        d = st["sug"]
        n = d.nums
        st["before"] = (d.verts.copy(), n["volume_yd3"], n["length_ft"], n["max_cut_ft"])
        log.append(f"drag {d.name} before: {n['length_ft']:,.0f} ft, {n['volume_yd3']:,.0f} yd3, "
                   f"max cut {n['max_cut_ft']:.2f} ft, outlet {d.outlet}")
    S_(before, "d1_drag_before.png", 1200)

    def during():
        w = W()
        d = st["sug"]
        k = st["k"]
        nxv, nyv = D.unit_normals(d.x, d.y, 21)
        x, y = d.x[k], d.y[k]
        st["to"] = (x + nxv[k] * 14.0, y + nyv[k] * 14.0)
        mouse("left_down", x, y)
        for f in np.linspace(0.2, 1.0, 5):
            mouse("move", x + (st["to"][0] - x) * f, y + (st["to"][1] - y) * f)
    S_(during, "d2_dragging_line_sideways.png", 1200)

    def after():
        w = W()
        d = st["sug"]
        mouse("left_up", *st["to"])
        n = d.nums
        v0, vol0, L0, mc0 = st["before"]
        moved = float(np.max(np.hypot(*(D.stations(d.verts, 5)[0:2] - np.array(D.stations(v0, 5)[0:2])[:, :len(D.stations(d.verts, 5)[0])])))) if False else None
        log.append(f"drag {d.name} after: {n['length_ft']:,.0f} ft, {n['volume_yd3']:,.0f} yd3, "
                   f"max cut {n['max_cut_ft']:.2f} ft, outlet {d.outlet}; verts {len(v0)} -> {len(d.verts)}; "
                   f"volume changed {n['volume_yd3'] - vol0:+,.0f} yd3")
    S_(after, "d3_drag_after_numbers_updated.png", 2500)

    # (e) synthetic test field: a suggestion that outlets into its existing drain
    def open_synthetic():
        import importlib.util
        import tempfile
        spec = importlib.util.spec_from_file_location("synthetic_field", os.path.join(ROOT, "tools", "synthetic_field.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        folder = m.make(os.path.join(tempfile.mkdtemp(prefix="cutview-syn-"), "synthetic_field"), True)
        from .app import open_field_window
        src = S.detect_folder(folder)
        nw = open_field_window(src, W(), show_notes=False)
        st["win"] = nw
        res = nw.run_suggest()
        d = res.ditches[0] if res.ditches else None
        if d is not None:
            nw.select(d)
            nw.look_at(d.x[len(d.x) // 2], d.y[len(d.y) // 2], 330, 60, -5)
            log.append(f"synthetic: {d.name} outlet {d.outlet} ({'existing drain' if d.outlet == WEST else ''}), "
                       f"{d.nums['volume_yd3']:,.0f} yd3, join {d.join}")
        log.append("synthetic layers: " + ", ".join(lab for _, lab, _, _ in nw.layers))
    S_(open_synthetic, "e_synthetic_suggestion_outlets_into_existing_drain.png", 3000)


    def run(i=0):
        if i >= len(steps):
            for line in log:
                print("demo12:", line, flush=True)
            print("demo12 done", flush=True)
            app.quit()
            return
        fn, name, wait = steps[i]
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("demo12 step failed:", name, e, flush=True)
        W().plotter.render()
        app.processEvents()

        def after_():
            if name:
                grab(name)
            run(i + 1)
        QtCore.QTimer.singleShot(wait, after_)

    run()
