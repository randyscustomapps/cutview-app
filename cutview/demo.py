"""Scripted screenshots of the running app (no person needed). Started by `--shots DIR`; quits when done.

Each step changes the real app state the same way the mouse/Menu would, waits for the 3D view to paint
(and the sharper close-up tiles to load), then grabs the window from the X screen (so tooltips, the Menu popup
and dialogs are included). Ditches drawn here are never saved (the app runs without the user file).
"""
import os
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import ditch as D


def run_demo(win, outdir):
    os.makedirs(outdir, exist_ok=True)
    app = QtWidgets.QApplication.instance()
    f = win.field
    steps = []
    S = lambda fn, name=None, wait=900: steps.append((fn, name, wait))
    byname = lambda n: next(d for d in f.ditches if d.name == n)
    state = {}
    log = []

    def settle():
        """Let the view load its sharp tiles before a screenshot."""
        win.update_lod(budget=None)
        win.plotter.render()
        app.processEvents()

    def grab(name):
        settle()
        geo = win.frameGeometry()
        pix = QtGui.QGuiApplication.primaryScreen().grabWindow(0, geo.x(), geo.y(), geo.width(), geo.height())
        path = os.path.join(outdir, name)
        pix.save(path)
        print("screenshot", path, win.lod_stats(), flush=True)
        return pix

    def screen_of(x, y):
        px, py = win.world_to_display(x, y)
        w = win.plotter.interactor
        return px, py, w.mapToGlobal(QtCore.QPoint(int(px), int(w.height() - py)))

    def hover_world(x, y):
        px, py, gp = screen_of(x, y)
        QtGui.QCursor.setPos(gp)
        win.hover_at(px, py, gp)

    def click_world(x, y):
        px, py, gp = screen_of(x, y)
        QtGui.QCursor.setPos(gp)
        win.map_click(px, py)

    d6 = lambda: byname("D6")
    k6 = lambda: int(np.argmin(np.abs(d6().s * D.M2FT - 2099)))

    def d6_close(ve=1.0, dist=80, elev=20):
        win.select(d6())
        win.menu.ve.setValue(int(round(ve * 2)))
        win.look_at(d6().x[k6()], d6().y[k6()], dist, elev, -25)

    # (a) first open, whole field
    S(lambda: None, "a_first_open_whole_field.png", 2500)
    # (b) / (c) D6 close-up at 1x and 3x
    S(lambda: d6_close(1.0), "b_d6_closeup_1x.png", 2500)
    S(lambda: d6_close(3.0), "c_d6_closeup_3x.png", 2500)
    S(lambda: d6_close(1.0, 300, 35), None, 800)
    # (d) Menu open
    S(lambda: win.open_menu(), "d_menu_open.png", 1000)
    S(lambda: win.menu.hide(), None, 300)
    # (e) Hover height OFF: no height near the cursor, profile mark still follows the map
    S(lambda: (win.menu.hover.setChecked(False),
               hover_world(d6().x[k6() + 40] + 0.4, d6().y[k6() + 40])), "e_hover_off_profile_mark_still_linked.png", 1500)
    # (f) Hover height ON: live feet
    S(lambda: (win.menu.hover.setChecked(True),
               hover_world(d6().x[k6() + 40] + 0.4, d6().y[k6() + 40])), "f_hover_on_live_feet.png", 1500)
    # (g) D9 selected: numbers straight from the plan table
    def d9():
        win.tip.hide()
        win.home_view()
        win.select(byname("D9"))
        n = byname("D9").nums
        log.append(f"D9 shown: {n['length_ft']:.0f} ft, {n['grade_avg_pct']:.3f} %, {n['max_cut_ft']:.2f} ft, "
                   f"{n['volume_yd3']:.1f} yd3, source {n['source']}")
    S(d9, "g_d9_selected_plan_table_numbers.png", 2000)

    # (h) new ditch: last click lands near D6 -> snapped, bottom meets D6's bottom
    nxv, nyv = D.unit_normals(d6().x, d6().y, 21)

    def new_path():
        k = int(0.65 * (len(d6().x) - 1))
        state["k"] = k
        bx, by, nx_, ny_ = d6().x[k], d6().y[k], nxv[k], nyv[k]
        tx, ty = -ny_, nx_
        pts = [(bx + nx_ * 150 + tx * 8, by + ny_ * 150 + ty * 8), (bx + nx_ * 100 - tx * 4, by + ny_ * 100 - ty * 4),
               (bx + nx_ * 50, by + ny_ * 50)]
        win.start_new_ditch()
        win.look_at(bx + nx_ * 70, by + ny_ * 70, 260, 50, -15)
        settle()
        for x, y in pts:
            click_world(x, y)
        # last click 1.6 m off D6's centreline: snaps onto D6
        state["last"] = (bx + nx_ * 1.6, by + ny_ * 1.6)
        hover_world(*state["last"])
    S(new_path, "h1_new_ditch_last_point_snaps_to_d6.png", 2000)

    def last_click():
        win.tip.hide()
        click_world(*state["last"])
    S(last_click, None, 800)

    def save():
        win.save_new_ditch(("North arm", f.defaults.copy()))
        d = win.selected
        j = d.join or {}
        log.append(f"new ditch outlet: {d.outlet}, join {j}, end invert {d.inv[-1]:.3f} m, "
                   f"D6 invert there {j.get('bottom_z', float('nan')):.3f} m, min grade "
                   f"{d.nums['grade_min_pct']:.3f} %")
        k = state["k"]
        win.look_at(d6().x[k], d6().y[k], 140, 40, -20)
    S(save, "h2_new_ditch_saved_outlet_meets_d6_bottom.png", 2500)

    # (h3) Edit path + Undo last edit
    def edit():
        win.toggle_edit()
        v = win.edit_verts.copy()
        v[1] = v[1] + np.array([10.0, 6.0])
        win.edit_verts = v
        win.commit_edit()
    S(edit, "h3_edit_path_moved_dot.png", 1500)
    S(lambda: win.undo_edit(), "h4_edit_path_after_undo.png", 1500)

    def drop_new():
        win.finish_edit()
        d = win.selected
        if d is not None and d.kind == "new":
            win.selected = None
            f.remove_ditch(d)
            win.profile.show_ditch(None)
            win.after_field_change()
    S(drop_new, None, 500)

    # (i) elevation colour + hillshade
    def elev():
        win.select(None)
        win.elev_combo.setCurrentText("Earth")
        win.layer_sl["elev"].setValue(70)
        win.layer_cb["elev"].setChecked(True)
        win.home_view()
    S(elev, "i_elevation_colour_earth_with_hillshade.png", 2500)

    def elev_off():
        win.layer_cb["elev"].setChecked(False)
        win.elev_combo.setCurrentText("Rainbow")
    S(elev_off, None, 500)
    # (j) puddles at the defaults
    S(lambda: (win.pud_depth.setValue(4), win.pud_size.setValue(10), win.top_view()),
      "j_puddles_2in_2500sqft_top_view.png", 2500)

    # (k) layer opacity change, timed
    def opac():
        win.home_view()
        settle()
        t = time.time()
        win.layer_sl["ortho"].setValue(40)
        app.processEvents()
        log.append(f"ortho opacity 100 -> 40 %: {time.time() - t:.3f} s until the frame was drawn")
    S(opac, "k_ortho_opacity_40pct.png", 1500)
    S(lambda: win.layer_sl["ortho"].setValue(100), None, 500)
    # top view close-up (orthographic)
    S(lambda: (win.top_view(), win.zoom_at(*win.world_to_display(d6().x[k6()], d6().y[k6()]), 1)), None, 300)
    S(lambda: [win.zoom_at(*win.world_to_display(d6().x[k6()], d6().y[k6()]), 1) for _ in range(9)],
      "l_top_view_zoomed_on_d6.png", 2500)

    def run(i=0):
        if i >= len(steps):
            for line in log:
                print("demo:", line, flush=True)
            print("demo done", flush=True)
            app.quit()
            return
        fn, name, wait = steps[i]
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("demo step failed:", name, e, flush=True)
        win.plotter.render()
        app.processEvents()

        def after():
            if name:
                grab(name)
            run(i + 1)
        QtCore.QTimer.singleShot(wait, after)

    run()
