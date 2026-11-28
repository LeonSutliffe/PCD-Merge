"""The app window end to end (headless): add scans, align, save the project,
reopen it from the cache, merge from disk."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pytestqt")
pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402

from pcd_merge.exporters import write_cloud  # noqa: E402
from pcd_merge.readers import read_cloud  # noqa: E402
from pcd_merge.synthetic import make_scan, make_scene, make_transform  # noqa: E402


@pytest.fixture
def scans(tmp_path):
    scene = make_scene(seed=0, density=60)
    poses = [make_transform(0.0, 0.0, (-4, 0, 1.5)), make_transform(6.0, 0.02, (3, 2, 1.5))]
    paths = []
    for i, (p, ext) in enumerate(zip(poses, (".pcd", ".laz"))):
        path = str(tmp_path / f"scan{i}{ext}")
        write_cloud(path, make_scan(scene, p[:2, 3], 16, p, seed=i))
        paths.append(path)
    return paths


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("PCD_MERGE_CONFIG_DIR", str(tmp_path / "cfg"))
    from pcd_merge.gui import MainWindow
    from pcd_merge.gui import main_window as mw

    # never ask "save first?" about an untitled project (a modal box would hang the test)
    monkeypatch.setattr(mw.QMessageBox, "question",
                        lambda *a, **k: mw.QMessageBox.Discard)
    wins = []

    def make():
        w = MainWindow()
        qtbot.addWidget(w)
        wins.append(w)
        return w

    yield make
    for w in wins:
        w.doc.dirty = False  # no "save first?" question when the test closes it


def _wait(qtbot, win, timeout=120_000):
    qtbot.waitUntil(lambda: not win.tasks.busy, timeout=timeout)


def test_layout_has_modes_tree_view_and_panels(window):
    win = window()
    # (a fourth tab, Model, is the optional add-on in pcd_merge/cad)
    assert [win.modes.tabText(i) for i in range(win.modes.count())][:3] == ["Align", "Edit",
                                                                             "Inspect"]
    win.modes.setCurrentIndex(1)
    assert win.right.currentWidget() is win.edit_panel
    win.modes.setCurrentIndex(0)
    assert win.right.currentWidget() is win.align_panel
    assert not win.align_panel.b_align.isEnabled()
    assert "Untitled" in win.windowTitle()


def test_align_save_reopen_and_merge(window, qtbot, scans, tmp_path, monkeypatch):
    win = window()
    win.load_paths(scans)
    _wait(qtbot, win)
    assert len(win.doc.scans) == 2 and win.align_panel.b_align.isEnabled()
    ap = win.align_panel
    # the steps: scans added, Align is next
    assert (ap.step_add.state, ap.step_align.state, ap.step_check.state,
            ap.step_merge.state) == ("done", "current", "todo", "todo")
    win.align_panel.voxel.setValue(0.3)
    win.align_panel.start_align()
    _wait(qtbot, win)
    assert win.doc.result is not None and win.doc.quality is not None
    assert win.align_panel.grade_label.text().startswith("Alignment quality")
    assert (ap.step_align.state, ap.step_check.state, ap.step_merge.state) == (
        "done", "current", "ready")
    assert ap.pairs.rows and not ap.b_align.property("primary")
    assert not ap.manual.isVisibleTo(ap)
    ap.b_by_hand.click()  # Fix by hand opens align-by-hand
    assert ap.manual.isVisibleTo(ap)

    win.doc.save_as(str(tmp_path / "Site"))
    folder = win.doc.project.folder
    assert os.path.isfile(os.path.join(folder, "project.json"))
    win.doc.set_visible(1, False)  # autosaved shortly after
    qtbot.waitUntil(lambda: not win.doc.dirty, timeout=5000)

    other = window()
    other.open_project(folder)
    assert not other.tasks.busy  # previews came from the cache: nothing to read
    doc = other.doc
    assert [s.cloud for s in doc.scans] == [None, None]
    assert all(len(s.sample) for s in doc.scans)
    assert doc.result is not None and doc.quality.grade == win.doc.quality.grade
    assert doc.scans[1].entry.visible is False
    assert np.allclose(doc.transforms()[1], win.doc.transforms()[1])
    assert other.align_panel.voxel.value() == pytest.approx(0.3)
    assert other.view.aligned_shown()

    # Merge without loading the scans: streamed from the files.
    from pcd_merge.gui import align_panel as ap

    out = str(tmp_path / "merged.ply")
    monkeypatch.setattr(ap.QFileDialog, "getSaveFileName", lambda *a, **k: (out, ""))
    monkeypatch.setattr(ap.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(ap.QMessageBox, "question", lambda *a, **k: ap.QMessageBox.Yes)
    other.align_panel.merge()
    _wait(qtbot, other)
    assert [s.cloud for s in doc.scans] == [None, None]
    n = sum(len(read_cloud(p)) for p in scans)
    assert len(read_cloud(out)) == n
    assert doc.project.exports[-1]["points"] == n
    # The merged cloud is listed, shown instead of the scans, and can be hidden.
    _wait(qtbot, other)
    ex = doc.project.exports[-1]
    assert ex["visible"] and len(doc.visible_exports()) == 1
    assert not any(s.entry.visible for s in doc.scans)
    item = other.project_panel.g_exports.child(0)
    assert "merged.ply" in item.text(0)
    item.setCheckState(0, Qt.Unchecked)
    assert not ex["visible"] and doc.visible_exports() == []
    item = other.project_panel.g_exports.child(0)
    item.setCheckState(0, Qt.Checked)
    assert len(doc.visible_exports()) == 1  # from memory / the cache, no re-read
    assert not other.tasks.busy

    # Align again after reopening loads the clouds first.
    other.align_panel.start_align()
    _wait(qtbot, other)
    assert all(s.cloud is not None for s in doc.scans)


def test_missing_scan_is_flagged_and_relocated(window, qtbot, scans, tmp_path, monkeypatch):
    win = window()
    win.load_paths(scans)
    _wait(qtbot, win)
    win.doc.save_as(str(tmp_path / "Site"))
    folder = win.doc.project.folder
    moved = tmp_path / "moved"
    moved.mkdir()
    for p in scans:
        os.replace(p, moved / os.path.basename(p))
    from pcd_merge.gui import main_window as mw

    warned = []
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    other = window()
    other.open_project(folder)
    assert warned and "missing" in warned[0]
    assert "file missing" in other.project_panel.g_scans.child(0).text(0)
    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(moved / os.path.basename(scans[0])), ""))
    other._locate(0)
    assert other.doc.project.check_scans() == []  # the neighbour was found too


def test_close_project_saves_and_empties_the_window(window, qtbot, scans, tmp_path):
    win = window()
    win.load_paths(scans)
    _wait(qtbot, win)
    win.doc.save_as(str(tmp_path / "Site"))
    folder = win.doc.project.folder
    win.doc.set_visible(0, False)
    win.close_project()
    assert win.doc.scans == [] and not win.doc.project.saved
    assert "Untitled" in win.windowTitle()
    from pcd_merge.project import Project

    assert Project.open(folder).scans[0].visible is False  # saved on close


def test_edit_mode_select_delete_undo_and_save(window, qtbot, scans, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint

    from pcd_merge.edits import Box
    from pcd_merge.gui import align_panel as ap
    from pcd_merge.gui.view3d import HAVE_GL

    win = window()
    win.resize(1200, 800)
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    doc, panel, view = win.doc, win.edit_panel, win.view
    win.modes.setCurrentIndex(1)
    assert win.right.currentWidget() is panel and view.edit_mode
    assert not panel.b_delete.isEnabled() and not win.a_undo.isEnabled()

    # select one half of the scan (as a tool would: regions in space)
    full = read_cloud(scans[0]).data
    cut = float(np.median(full["x"]))
    half = Box([-1e3, -1e3, -1e3], [cut, 1e3, 1e3])
    panel.begin_selection(add=False, kind="box")
    panel.extend_selection(half)
    shown, est = panel.selected_estimate()
    assert shown > 0 and est == pytest.approx(len(full) / 2, rel=0.1)
    assert panel.b_delete.isEnabled() and win.a_delete.isEnabled()
    panel.delete_selection()
    assert len(doc.edits.point_edits) == 1 and panel.history.count() == 1
    assert "Deleted about" in panel.history.item(0).text()
    assert not panel.regions and not panel.b_delete.isEnabled()
    proj, hidden = view.project_points(0)
    assert np.array_equal(hidden, proj[:, 0] <= cut)
    assert win.a_undo.isEnabled()
    panel.undo()
    assert not doc.edits and not view.project_points(0)[1].any() and win.a_redo.isEnabled()
    panel.redo()
    assert len(doc.edits.point_edits) == 1

    if HAVE_GL:
        # the brush picks the drawn point under the mouse
        win.show()
        qtbot.waitExposed(win)
        panel.choose_tool("brush")
        assert view.tool is not None and view.tool.name == "brush"
        gv = view.view
        mvp = view.camera_mvp()
        keep = proj[~hidden]
        target = keep[len(keep) // 2]
        c = mvp @ np.r_[target, 1.0]
        x = (c[0] / c[3] + 1) / 2 * gv.width()
        y = (1 - c[1] / c[3]) / 2 * gv.height()
        hit = view.pick(QPoint(int(round(x)), int(round(y))))
        assert hit is not None and hit[0] > cut  # deleted points are not picked
        qtbot.mouseClick(gv, Qt.LeftButton, pos=QPoint(int(round(x)), int(round(y))))
        assert panel.regions and panel.kinds == ["brush"]
        panel.clear_selection()
        panel.choose_tool(None)
        assert view.tool is None

    # save the cleaned scan: every full-resolution point of the deleted half is left out
    out = str(tmp_path / "clean.pcd")
    monkeypatch.setattr(ap.QFileDialog, "getSaveFileName", lambda *a, **k: (out, ""))
    monkeypatch.setattr(ap.QMessageBox, "information", lambda *a, **k: None)
    assert panel.b_save.isEnabled()
    panel._save()
    _wait(qtbot, win)
    got = read_cloud(out).data
    assert len(got) == int((full["x"] > cut).sum()) and got["x"].min() > cut

    # leaving Edit drops the tool and the selection, and the deleted points stay hidden
    win.modes.setCurrentIndex(0)
    assert not view.edit_mode and view.tool is None
    assert view.project_points(0)[1].any()
    win.doc.dirty = False  # untitled project with work in it: no "save first?" on close


def test_edit_mode_split_into_parts_and_save_one(window, qtbot, scans, tmp_path, monkeypatch):
    from pcd_merge.gui import align_panel as ap
    from pcd_merge.gui.edit_tools import cut_plane

    win = window()
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    doc, panel, view = win.doc, win.edit_panel, win.view
    win.modes.setCurrentIndex(1)
    # clean-up options now live in Edit
    assert win.align_panel.cleanup_box.parent() is not None
    assert panel.isAncestorOf(win.align_panel.cleanup_box)

    full = read_cloud(scans[0]).data
    panel.split_height.setValue(float(np.median(full["z"])))
    h = panel.split_height.value()  # rounded to centimetres
    panel.split_at_height()
    parts = doc.edits.parts
    assert [p.name for p in parts] == [f"above {h:.2f} m", f"below {h:.2f} m"]
    tree = win.project_panel.g_parts
    assert tree.childCount() == 2 and not tree.isDisabled()
    # hide the lower part: its points are not drawn
    tree.child(1).setCheckState(0, Qt.Unchecked)
    assert not parts[1].visible
    proj, hidden = view.project_points(0)
    assert np.array_equal(hidden, proj[:, 2] < h)
    # the split target is now a part; split the upper part again with a cut line
    assert panel.split_target.currentData() == parts[0].id
    mvp = np.diag([0.1, 0.1, -0.1, 1.0])  # looking straight down, orthographic
    plane = cut_plane(np.array([0.0, -1.0]), np.array([0.0, 1.0]), mvp)  # the line x = 0
    assert abs(abs(plane.normal[0]) - 1) < 1e-9 and abs(plane.offset) < 1e-9
    panel.split_with(plane, ("Side A", "Side B"))
    names = [p.name for p in doc.edits.parts]
    assert names[0] == f"below {h:.2f} m" and names[1].endswith("Side A")
    panel.undo()
    assert len(doc.edits.parts) == 2
    # rename in the tree
    win.project_panel.g_parts.child(0).setText(0, "Upstairs")
    assert doc.edits.parts[0].name == "Upstairs"

    # save one part on its own: the Save As window names the part
    out = str(tmp_path / "upstairs.pcd")
    seen = {}

    def dialog(parent, title, start, filters, chosen):
        seen["title"], seen["start"] = title, start
        return out, chosen

    monkeypatch.setattr(ap.QFileDialog, "getSaveFileName", dialog)
    monkeypatch.setattr(ap.QMessageBox, "information", lambda *a, **k: None)
    win.save_part(doc.edits.parts[0].id)
    _wait(qtbot, win)
    got = read_cloud(out).data
    assert len(got) == int((full["z"] >= h).sum())
    assert seen["title"] == "Save part: Upstairs"
    assert os.path.basename(seen["start"]).endswith(" - Upstairs.pcd")

    # colour by height draws without the alignment error option
    view.colour_mode.setCurrentIndex(2)
    view.redraw()
    win.doc.dirty = False


def test_walk_through_opens_reports_and_falls_back(window, qtbot, scans, tmp_path, monkeypatch):
    from pcd_merge import flythrough
    from pcd_merge.gui import main_window as mw

    shown = []
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    win = window()
    win.load_paths([scans[0]])
    win.walk_through()  # still loading: says so instead of doing nothing
    assert shown and "still running" in shown[0]
    _wait(qtbot, win)
    win.walk_through()
    _wait(qtbot, win)
    assert win.view.walking
    # the changing help and point-count texts never make the window wider
    walk = win.view._walk
    win.show()
    qtbot.waitExposed(win)
    width = win.width()
    walk.help.setText("W A S D: move " * 40)
    walk.info.setText("123.4 M of 567.8 M points drawn   60 fps " * 5)
    qtbot.wait(50)
    assert win.width() == width and walk.minimumSizeHint().width() < 700
    win.view.leave_walk()
    assert not win.view.walking

    # after a merge the scans are hidden and the merged cloud shown: walk through that
    merged = str(tmp_path / "merged.pcd")
    write_cloud(merged, read_cloud(scans[1]).data)
    win.doc.project.record_export(merged, 10, visible=True)
    win.doc.set_visible(0, False)
    win.walk_through()
    _wait(qtbot, win)
    assert win.view.walking  # before, this did nothing at all
    win.view.leave_walk()
    win.doc.project.exports.clear()
    win.doc.set_visible(0, True)

    # if the walk-through cannot be built inside the window, it opens in its own
    real = flythrough.FlyThroughWindow

    def embedded_fails(scene, title="", parent=None, on_exit=None):
        if on_exit is not None:
            raise RuntimeError("no second OpenGL view here")
        return real(scene, title)

    monkeypatch.setattr(flythrough, "FlyThroughWindow", embedded_fails)
    win.walk_through()
    _wait(qtbot, win)
    assert not win.view.walking and win.view._walk_window.isVisible()
    assert "window of its own" in win.tasks.status.text()
    win.view._walk_window.close()
    win.doc.dirty = False


def test_unexpected_errors_are_shown_and_logged(tmp_path, monkeypatch, qtbot):
    import sys

    from pcd_merge.gui import main_window as mw

    monkeypatch.setenv("PCD_MERGE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # restored afterwards
    boxes = []
    monkeypatch.setattr(mw.QMessageBox, "exec", lambda self: boxes.append(self.text()))
    mw.install_error_handler()
    try:
        raise ValueError("boom")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    assert boxes and "ValueError: boom" in boxes[0]
    log = (tmp_path / "cfg" / "error.log").read_text()
    assert "ValueError: boom" in log and "Traceback" in log


def test_colour_by_intensity_and_rgb(window, qtbot, scans, tmp_path):
    from pcd_merge.pcd_io import write_pcd
    from pcd_merge.readers import pack_rgb

    # a scan with colour as well as intensity
    d = read_cloud(scans[0]).data
    rgb = np.zeros(len(d), dtype=[(n, d.dtype[n]) for n in d.dtype.names] + [("rgb", "<f4")])
    for n in d.dtype.names:
        rgb[n] = d[n]
    rgb["rgb"] = pack_rgb(np.full(len(d), 200), np.full(len(d), 10), np.full(len(d), 30))
    coloured = str(tmp_path / "coloured.pcd")
    write_pcd(coloured, rgb)

    win = window()
    win.load_paths([coloured])
    _wait(qtbot, win)
    view, doc = win.view, win.doc
    scan = doc.scans[0]
    assert set(scan.attrs) == {"intensity", "rgb"} and len(scan.attrs["rgb"]) == len(scan.sample)
    assert scan.attrs["rgb"][0].tolist() == [200, 10, 30]
    model = view.colour_mode.model()
    assert model.item(3).isEnabled() and model.item(4).isEnabled()
    for k in (3, 4):
        view.colour_mode.setCurrentIndex(k)
        view.redraw()
        colours = view._items[-1].color
        assert colours.ndim == 2 and len(colours) > 0
    assert np.allclose(colours[0, :3], [200 / 255, 10 / 255, 30 / 255], atol=1e-3)

    # the colours come back from the cache when the project is reopened
    doc.save_as(str(tmp_path / "Coloured"))
    other = window()
    other.open_project(doc.project.folder)
    assert not other.tasks.busy
    assert np.array_equal(other.doc.scans[0].attrs["intensity"], scan.attrs["intensity"])


def test_measure_in_every_mode_list_export_and_reopen(window, qtbot, scans, tmp_path):
    import csv

    from PySide6.QtCore import QPoint

    from pcd_merge.gui.view3d import HAVE_GL

    win = window()
    win.resize(1200, 800)
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    doc, view, panel = win.doc, win.view, win.inspect_panel
    if not HAVE_GL:
        pytest.skip("no OpenGL")
    win.show()
    qtbot.waitExposed(win)

    # the Measure button above the view works in Align mode too
    assert view.b_measure.isEnabled()
    view.b_measure.click()
    assert view.tool is not None and view.tool.name == "measure" and view.b_measure.isChecked()
    gv = view.view
    proj, _ = view.project_points(0)
    mvp = view.camera_mvp()

    def screen(p):
        c = mvp @ np.r_[p, 1.0]
        return QPoint(int(round((c[0] / c[3] + 1) / 2 * gv.width())),
                      int(round((1 - c[1] / c[3]) / 2 * gv.height())))

    a, b = proj[10], proj[len(proj) // 2]
    qtbot.mouseClick(gv, Qt.LeftButton, pos=screen(a))
    assert view._pending is not None and not doc.measurements
    qtbot.mouseClick(gv, Qt.LeftButton, pos=screen(b))
    assert len(doc.measurements) == 1 and view._pending is None
    m = doc.measurements[0]
    assert m.kind == "distance"
    assert m.length == pytest.approx(float(np.linalg.norm(m.b - m.a)))
    assert "Measured: Distance" in win.tasks.status.text()
    assert len(view._meas_items) == 3  # line, end points, label
    assert win.project_panel.g_meas.childCount() == 1

    # Inspect opens with measuring on; a point measurement
    win.modes.setCurrentIndex(2)
    assert win.right.currentWidget() is panel and panel.measuring()
    panel.rb_point.setChecked(True)
    qtbot.mouseClick(gv, Qt.LeftButton, pos=screen(b))
    assert [x.kind for x in doc.measurements] == ["distance", "point"]
    assert panel.list.count() == 2 and panel.current_id() == doc.measurements[1].id
    assert panel.details.text().startswith("X ")

    # rename and hide from the tree, delete from the panel
    it = win.project_panel.g_meas.child(0)
    it.setText(0, "Door width")
    assert doc.measurements[0].name == "Door width"
    it = win.project_panel.g_meas.child(0)
    it.setCheckState(0, Qt.Unchecked)
    assert not doc.measurements[0].visible
    assert len(view._meas_items) == 2  # only the point: its marker and label

    out = str(tmp_path / "m.csv")
    panel.export_csv(out)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["name"] for r in rows][0] == "Door width" and rows[1]["kind"] == "point"

    # a screenshot, as shown and twice as large (where OpenGL draws: not headless)
    w, h = panel.save_screenshot(str(tmp_path / "shot.png"))
    if gv.isValid():
        assert (w, h) != (0, 0) and os.path.isfile(tmp_path / "shot.png")
        w2, h2 = panel.save_screenshot(str(tmp_path / "big.png"), 2)
        assert w2 == 2 * gv.width() and h2 == 2 * gv.height()
    else:
        assert (w, h) == (0, 0) and "could not be saved" in win.tasks.status.text()

    # measurements are saved in the project
    doc.save_as(str(tmp_path / "Measured"))
    other = window()
    other.open_project(doc.project.folder)
    assert [x.name for x in other.doc.measurements] == ["Door width", ""]
    assert other.inspect_panel.list.count() == 2

    # in Edit mode Measure takes over from the selection tools, and back
    win.modes.setCurrentIndex(1)
    win.edit_panel.choose_tool("brush")
    view.b_measure.click()
    assert view.tool.name == "measure" and win.edit_panel.tool_buttons[None].isChecked()
    win.edit_panel.choose_tool("lasso")
    assert view.tool.name == "lasso" and not view.b_measure.isChecked()
    win.modes.setCurrentIndex(2)

    panel.list.setCurrentRow(1)
    panel.delete_current()
    assert len(doc.measurements) == 1
    # leaving Inspect stops measuring
    win.modes.setCurrentIndex(0)
    assert view.tool is None and not view.b_measure.isChecked()


def test_align_by_hand_from_picked_points(window, qtbot, scans):
    from PySide6.QtCore import QPoint

    from pcd_merge.gui.view3d import HAVE_GL

    win = window()
    win.resize(1200, 800)
    win.load_paths(scans)
    _wait(qtbot, win)
    doc, view, box = win.doc, win.view, win.align_panel.manual
    assert not doc.aligned and box.isEnabled()
    assert (box.moving.currentIndex(), box.fixed.currentIndex()) == (1, 0)
    assert not box.b_apply.isEnabled()
    pose0 = make_transform(0.0, 0.0, (-4, 0, 1.5))
    pose1 = make_transform(6.0, 0.02, (3, 2, 1.5))
    truth = np.linalg.inv(pose0) @ pose1  # scan 1 -> scan 0's frame

    if HAVE_GL:
        win.show()
        qtbot.waitExposed(win)
        box.b_pick.click()
        assert box.picking() and view.only == {0, 1} and box.pick_scan() == 0
        # a click snaps to the fixed scan only
        proj, _ = view.project_points(0)
        mvp = view.camera_mvp()
        c = mvp @ np.r_[proj[5], 1.0]
        pos = QPoint(int(round((c[0] / c[3] + 1) / 2 * view.view.width())),
                     int(round((1 - c[1] / c[3]) / 2 * view.view.height())))
        qtbot.mouseClick(view.view, Qt.LeftButton, pos=pos)
        assert len(box.fixed_pts) == 1 and box.pick_scan() == 1
        box.undo_point()
        assert not box.fixed_pts

    # spots on scan 0, and the same spots in scan 1's frame, clicked a few cm off
    s0 = doc.scans[0].sample
    rng = np.random.default_rng(3)
    spots = s0[np.argsort(np.linalg.norm(s0[:, :2] - [7, 1], axis=1))[::97][:4]]
    inv = np.linalg.inv(truth)
    for p in spots:
        box.add_pick(p)
        box.add_pick(p @ inv[:3, :3].T + inv[:3, 3] + rng.normal(0, 0.03, 3))
    assert box.pairs() == 4 and box.b_apply.isEnabled()
    assert "agree within" in box.status.text()
    box.apply()
    _wait(qtbot, win)
    assert doc.aligned and doc.quality is not None
    t1 = doc.transforms()[1]
    assert np.abs(t1[:3, 3] - truth[:3, 3]).max() < 0.05
    assert np.abs(t1[:3, :3] - truth[:3, :3]).max() < 0.01
    assert "placed by hand" in win.align_panel.report.toPlainText()
    assert not box.picking() and view.only is None and not box.fixed_pts
    assert win.align_panel.b_merge.isEnabled()


def test_make_viewing_file_from_inspect(window, qtbot, scans, tmp_path, monkeypatch):
    import laspy

    from pcd_merge.gui import align_panel as ap

    win = window()
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    win.modes.setCurrentIndex(2)
    panel = win.inspect_panel
    assert panel.b_copc.isEnabled()  # one scan: no alignment needed
    out = str(tmp_path / "site.copc.laz")
    seen = {}

    def dialog(_parent, title, _start, _filters, chosen):
        seen["title"], seen["chosen"] = title, chosen
        return out, chosen

    monkeypatch.setattr(ap.QFileDialog, "getSaveFileName", dialog)
    monkeypatch.setattr(ap.QMessageBox, "information", lambda *a, **k: None)
    panel.b_copc.click()
    _wait(qtbot, win)
    assert seen["title"] == "Save viewing file" and "*.copc.laz" in seen["chosen"]
    with laspy.CopcReader.open(out) as r:
        assert len(r.query()) == len(read_cloud(scans[0]).data)
    assert win.doc.project.exports[-1]["path"] == out
    # the usual merge format is not changed by it
    assert win.doc.project.settings.get("export", {}).get("format") != ".copc.laz"
    win.doc.dirty = False


def test_export_for_revit_from_inspect(window, qtbot, scans, tmp_path, monkeypatch):
    import pye57

    from pcd_merge.gui import align_panel as ap
    from pcd_merge.gui import revit_help

    win = window()
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    win.modes.setCurrentIndex(2)
    panel = win.inspect_panel
    assert panel.b_revit.isEnabled()
    out = str(tmp_path / "site")  # no extension typed: .e57 is added
    seen, steps = {}, []

    def dialog(_parent, title, _start, filters, chosen):
        seen["title"], seen["filters"] = title, filters
        return out, chosen

    monkeypatch.setattr(ap.QFileDialog, "getSaveFileName", dialog)
    monkeypatch.setattr(revit_help.QMessageBox, "exec", lambda self: steps.append(self.text()))
    panel.b_revit.click()
    _wait(qtbot, win)
    assert seen["title"] == "Export for Revit" and seen["filters"].endswith("(*.e57)")
    e = pye57.E57(out + ".e57")
    h = e.get_header(0)
    assert e.scan_count == 1 and h["name"].value() == "site"
    assert len(e.read_scan_raw(0)["cartesianX"]) == len(read_cloud(scans[0]).data)
    assert steps and "ReCap" in steps[0] and "Origin to Origin" in steps[0]
    assert win.doc.project.settings.get("export", {}).get("format") != ".e57"
    win.doc.dirty = False


def test_walk_through_is_kept_and_panels_can_be_hidden(window, qtbot, scans):
    """Leaving the walk-through (to measure, say) and coming back must not
    build it again, and must come back where it was left."""
    from pcd_merge.gui import main_window as mw

    win = window()
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    built = []
    real = mw.walk_scene

    def counting(*a, **k):
        built.append(1)
        return real(*a, **k)

    mw.walk_scene = counting
    try:
        win.walk_through()
        assert win.view.b_walk.text().startswith("Preparing")
        _wait(qtbot, win)
        assert win.view.walking and len(built) == 1
        assert win.view.b_walk.text() == "Walk through"
        fly = win.view._walk.view
        fly.go_to([1.0, 2.0, 3.0], 45.0, -10.0)
        win.view.leave_walk()
        # a measurement does not change the scene
        from pcd_merge.measure import Measurement
        win.doc.add_measurement(Measurement("point", [[0, 0, 0]]))
        assert not win.tasks.busy and win.view.b_walk.isEnabled()
        win.walk_through()
        assert win.view.walking and len(built) == 1 and not win.tasks.busy
        cam = win.view._walk.view.cam
        assert np.allclose(cam.pos, [1, 2, 3]) and cam.yaw == pytest.approx(45.0)
        win.view.leave_walk()
        # edits don't need a new scene (they show at once); a new project does
        win.doc.edit_version += 1
        win.walk_through()
        assert win.view.walking and len(built) == 1
        win.view.leave_walk()
        win.forget_walk()
        win.walk_through()
        _wait(qtbot, win)
        assert len(built) == 2
    finally:
        mw.walk_scene = real

    # cancelling the preparation puts the button back
    win.view.leave_walk()
    win.forget_walk()
    win.walk_through()
    win.tasks.cancel()
    _wait(qtbot, win)
    assert win.view.b_walk.text() == "Walk through"

    # hide the side panels for a bigger view, from the menu or either button
    win.a_panels.trigger()
    assert win.right.isHidden() and win.project_panel.isHidden()
    assert win.view.b_panels.isChecked() and win.view.b_panels.text() == "Show panels"
    win.view.b_panels.click()
    assert not win.right.isHidden() and not win.a_panels.isChecked()
    win.walk_through()
    _wait(qtbot, win)
    if win.view.walking:
        win.view._walk.b_panels.click()
        assert win.right.isHidden() and win.a_panels.isChecked()
        win.view.leave_walk()
        assert win.view.b_panels.isChecked()
    win.set_panels_hidden(False)
    win.doc.dirty = False


def test_edit_and_measure_in_the_walk_through(window, qtbot, scans):
    """Every Edit tool and Measure work inside the walk-through, on the
    walk-through's own points, and edits show there at once."""
    from PySide6.QtCore import QPoint

    win = window()
    win.resize(1200, 800)
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    win.show()
    qtbot.waitExposed(win)
    doc, view, panel = win.doc, win.view, win.edit_panel
    win.modes.setCurrentIndex(1)  # Edit
    win.walk_through()
    _wait(qtbot, win)
    assert view.walking
    walk = view._walk
    fly = walk.view
    sc = fly.scene
    assert sc.edits is not None and sc.project_frame

    def screen(i):
        """Where vertex i is on the screen, and its project-frame position."""
        p = sc.vertices["pos"][i].astype(float) + sc.origin
        c = fly.camera_mvp() @ np.r_[p, 1.0]
        return QPoint(int(round((c[0] / c[3] + 1) / 2 * fly.width())),
                      int(round((1 - c[1] / c[3]) / 2 * fly.height()))), p

    def visible_vertex():
        mvp = fly.camera_mvp()
        p = sc.vertices["pos"].astype(float) + sc.origin
        c = p @ mvp[:3, :3].T + mvp[:3, 3]
        w = p @ mvp[3, :3] + mvp[3, 3]
        ndc = c[:, :2] / np.maximum(w, 1e-9)[:, None]
        ok = np.flatnonzero((w > 1.0) & np.all(np.abs(ndc) < 0.5, axis=1))
        assert len(ok)
        return int(ok[len(ok) // 2])

    # brush: click selects the points around the picked one
    panel.choose_tool("brush")
    assert fly.tool is not None and fly.tool.name == "brush" and fly.tool.view is fly
    assert "Right-drag: look around" in walk.help.text()
    pt, _ = screen(visible_vertex())
    qtbot.mouseClick(fly, Qt.LeftButton, pos=pt)
    assert panel.regions and fly._selected is not None and fly._selected.any()
    assert not fly.locked  # with a tool, a click does not capture the mouse
    n_sel = int(fly._selected.sum())
    assert (fly._flags == 1).sum() == n_sel

    # delete: hidden at once in the walk-through, back with undo
    win.a_delete.trigger()
    assert len(doc.project.edits.point_edits) == 1
    assert sc.hidden is not None and sc.hidden.sum() >= n_sel
    assert (fly._flags == 2).sum() == sc.hidden.sum()
    panel.undo()
    assert sc.hidden is None
    panel.redo()
    assert sc.hidden is not None

    # restore: show the deleted points, select them, restore
    panel.cb_show_deleted.setChecked(True)
    assert sc.hidden is None and (fly._flags == 3).any()
    k = int(np.flatnonzero(sc.edits.deleted)[0])
    pt, p = screen(k)
    panel.choose_tool("brush")
    fly._hover_depth = None
    qtbot.mouseClick(fly, Qt.LeftButton, pos=pt)
    assert panel.regions
    panel.restore_selection()
    assert len(doc.project.edits.point_edits) == 2
    panel.cb_show_deleted.setChecked(False)

    # lasso and rectangle: the region stops just past the nearest surface
    panel.choose_tool("rectangle")
    assert walk.reach.isVisible() or not walk.isVisible()
    c = QPoint(fly.width() // 2, fly.height() // 2)
    qtbot.mousePress(fly, Qt.LeftButton, pos=c - QPoint(60, 60))
    qtbot.mouseMove(fly, c + QPoint(60, 60))
    qtbot.mouseRelease(fly, Qt.LeftButton, pos=c + QPoint(60, 60))
    assert panel.regions
    r = panel.regions[-1]
    assert r.kind == "screen" and r.far is not None and r.far > 0
    assert fly._selected.any()
    panel.clear_selection()
    assert fly._selected is None or not fly._selected.any()

    # object: grown over the walk-through's points near the click
    panel.choose_tool("object")
    pt, _ = screen(visible_vertex())
    qtbot.mouseClick(fly, Qt.LeftButton, pos=pt)  # (may find no object: just no error)
    panel.clear_selection()

    # cut line: splits the site into two parts
    panel.choose_tool("cut")
    qtbot.mousePress(fly, Qt.LeftButton, pos=QPoint(fly.width() // 2, 20))
    qtbot.mouseMove(fly, QPoint(fly.width() // 2, fly.height() - 20))
    qtbot.mouseRelease(fly, Qt.LeftButton, pos=QPoint(fly.width() // 2, fly.height() - 20))
    assert len(doc.project.edits.parts) == 2
    doc.set_part_visible(doc.project.edits.parts[0].id, False)
    assert sc.edits.outside_parts.any() and sc.hidden is not None

    # measure (M) works in the walk-through: two clicks, saved in the project
    win.a_measure.trigger()
    assert fly.tool is not None and fly.tool.name == "measure"
    vis = np.flatnonzero(~sc.hidden)
    mvp = fly.camera_mvp()
    p = sc.vertices["pos"][vis].astype(float) + sc.origin
    w = p @ mvp[3, :3] + mvp[3, 3]
    ndc = (p @ mvp[:3, :3].T + mvp[:3, 3])[:, :2] / np.maximum(w, 1e-9)[:, None]
    ok = vis[(w > 1.0) & np.all(np.abs(ndc) < 0.6, axis=1)]
    a, _ = screen(int(ok[0]))
    b, _ = screen(int(ok[-1]))
    qtbot.mouseClick(fly, Qt.LeftButton, pos=a)
    assert fly._pending is not None
    qtbot.mouseClick(fly, Qt.LeftButton, pos=b)
    assert len(doc.measurements) == 1 and doc.measurements[0].kind == "distance"
    assert fly._pending is None
    # Esc first cancels a half-made measurement, then leaves the walk-through
    qtbot.mouseClick(fly, Qt.LeftButton, pos=a)
    qtbot.keyClick(fly, Qt.Key_Escape)
    assert fly._pending is None and view.walking
    fly.grab()  # the overlay draws the measurement without errors
    qtbot.keyClick(fly, Qt.Key_Escape)
    assert not view.walking
    assert view.tool is not None and view.tool.view is view  # back to the orbit view
    win.doc.dirty = False


def test_make_browser_walk_through(window, qtbot, scans, tmp_path, monkeypatch):
    from pcd_merge.gui import main_window as mw
    from pcd_merge.measure import Measurement

    monkeypatch.setattr(mw.QMessageBox, "exec", lambda self: 0)
    win = window()
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    win.modes.setCurrentIndex(2)
    panel = win.inspect_panel
    assert panel.b_web.isEnabled()
    win.doc.add_measurement(Measurement("point", [win.doc.origin()]))
    out = str(tmp_path / "site.html")
    win.make_browser_walk(20_000, out)
    _wait(qtbot, win)
    text = open(out, encoding="utf-8").read()
    assert text.startswith("<!doctype html>") and '"measurements":[{' in text
    assert "Saved the browser walk-through" in win.tasks.status.text()
    win.doc.dirty = False


def test_tool_keys_toggle_in_the_walk_through(window, qtbot, scans):
    """B R L O X and M choose a tool from the keyboard while walking (from
    any mode), and pressing the same key again turns it off."""
    win = window()
    win.resize(1200, 800)
    win.load_paths([scans[0]])
    _wait(qtbot, win)
    win.show()
    qtbot.waitExposed(win)
    win.modes.setCurrentIndex(2)  # Inspect: measuring is on
    win.walk_through()
    _wait(qtbot, win)
    fly = win.view._walk.view
    win.activateWindow()
    fly.setFocus()
    qtbot.waitUntil(fly.hasFocus)
    name = lambda: fly.tool.name if fly.tool is not None else None  # noqa: E731
    assert name() == "measure"
    qtbot.keyClick(fly, Qt.Key_M)  # M: measuring off
    assert name() is None and not win.view.b_measure.isChecked()
    qtbot.keyClick(fly, Qt.Key_M)  # and on again
    assert name() == "measure"
    qtbot.keyClick(fly, Qt.Key_B)  # B from Inspect: Edit, brush
    assert win.modes.currentIndex() == 1 and name() == "brush"
    assert not win.view.b_measure.isChecked()
    assert "B: tool off" in win.view._walk.help.text()
    qtbot.keyClick(fly, Qt.Key_B)  # B again: off
    assert name() is None and win.edit_panel.current_tool() is None
    for key, tool in ((Qt.Key_R, "rectangle"), (Qt.Key_L, "lasso"), (Qt.Key_O, "object"),
                      (Qt.Key_X, "cut")):
        qtbot.keyClick(fly, key)
        assert name() == tool
    qtbot.keyClick(fly, Qt.Key_M)  # measuring replaces the cut line
    assert name() == "measure"
    qtbot.keyClick(fly, Qt.Key_V)  # V: just move
    assert name() is None
    assert win.view.walking  # none of it left the walk-through
    # W still walks
    before = fly.cam.pos.copy()
    qtbot.keyPress(fly, Qt.Key_W)
    qtbot.wait(150)
    qtbot.keyRelease(fly, Qt.Key_W)
    assert not np.allclose(fly.cam.pos, before)
    win.doc.dirty = False


def test_save_as_starts_in_the_last_folder_saved_to(window, qtbot, scans, tmp_path,
                                                     monkeypatch):
    """Every export asks where to save, starting where the last one went."""
    from pcd_merge.gui import save_dialog as sd

    win = window()
    win.load_paths(scans[:1])
    _wait(qtbot, win)
    seen = []
    target = tmp_path / "elsewhere"
    target.mkdir()

    def dialog(parent, title, start, filters, chosen=""):
        seen.append(start)
        return str(target / os.path.basename(start)), chosen

    monkeypatch.setattr(sd.QFileDialog, "getSaveFileName", dialog)
    # first time: the scans' folder, with a usable name
    path, _ = sd.ask_save_path(win, "Save", "Site - above 2.00 m: A.pcd", "PCD (*.pcd)",
                               doc=win.doc)
    assert seen[-1] == os.path.join(os.path.dirname(scans[0]), "Site - above 2.00 m A.pcd")
    # every export after that starts where the last file went
    win.inspect_panel._export_csv()
    assert os.path.dirname(seen[-1]) == str(target)
    assert os.path.isfile(target / "measurements.csv")
    win.inspect_panel._screenshot_dialog()
    assert seen[-1] == str(target / "screenshot.png")
    # a file usually saved in place (adding to a merged cloud) keeps its own path
    sd.ask_save_path(win, "Save", "x.pcd", "PCD (*.pcd)", suggested=str(tmp_path / "m.pcd"))
    assert seen[-1] == str(tmp_path / "m.pcd")
    win.doc.dirty = False


def test_tool_rail_mode_keys_and_selection_bar(window, qtbot, scans):
    """The tool buttons on the view pick the same tools as the keys, the
    keys 1-4 switch mode (but not while typing a number), and the floating
    selection bar follows the Edit selection."""
    from pcd_merge.gui import theme

    theme.apply()
    win = window()
    win.resize(1200, 800)
    win.load_paths(scans)
    _wait(qtbot, win)
    win.show()
    qtbot.waitExposed(win)
    rail, bar = win.rail, win.sel_bar
    if rail is None:
        pytest.skip("no OpenGL here")
    # Align: only the ruler shows
    assert not rail.buttons["brush"].isVisible() and rail.b_measure.isVisible()
    # 2: Edit mode, and the tools appear
    win.activateWindow()
    qtbot.waitUntil(win.isActiveWindow)
    win.view.view.setFocus()
    qtbot.keyClick(win.view.view, Qt.Key_2)
    assert win.modes.currentIndex() == 1
    assert rail.buttons["brush"].isVisible()
    rail.buttons["brush"].click()
    assert win.edit_panel.current_tool() == "brush" and rail.buttons["brush"].isChecked()
    rail.b_measure.click()  # measuring takes over
    assert win.view.b_measure.isChecked() and rail.b_measure.isChecked()
    assert not rail.buttons["brush"].isChecked()
    rail.buttons["brush"].click()  # and the brush comes back (not off)
    assert win.edit_panel.current_tool() == "brush" and not win.view.b_measure.isChecked()
    rail.buttons["brush"].click()  # pressed again: off
    assert win.edit_panel.current_tool() is None and rail.buttons[None].isChecked()
    # typing a number in a box does not switch mode
    box = win.edit_panel.brush
    box.setFocus()
    qtbot.waitUntil(box.hasFocus)
    box.lineEdit().selectAll()
    qtbot.keyClick(box.lineEdit(), Qt.Key_1)
    assert win.modes.currentIndex() == 1 and box.value() == pytest.approx(1.0)
    # the selection bar
    assert not bar.isVisible()
    proj, _ = win.view.project_points(0)
    win.edit_panel.grow_at(proj[len(proj) // 3])
    assert win.edit_panel.regions and bar.isVisible()
    assert "points selected" in bar.label.text()
    n = len(win.doc.edits.edits) if hasattr(win.doc.edits, "edits") else None
    bar.b_delete.click()
    assert not win.edit_panel.regions and not bar.isVisible()
    assert win.doc.edits.can_undo()
    if n is not None:
        assert len(win.doc.edits.edits) == n + 1
    win.modes.setCurrentIndex(0)
    assert not rail.buttons["brush"].isVisible()
    win.doc.dirty = False


def test_automatic_cleanup_deletes_live_and_undoes(window, qtbot, scans):
    win = window()
    win.load_paths(scans)
    _wait(qtbot, win)
    ap, panel, view, doc = win.align_panel, win.edit_panel, win.view, win.doc
    ap.voxel.setValue(0.3)
    ap.start_align()
    _wait(qtbot, win)
    win.modes.setCurrentIndex(1)
    assert not ap.b_cleanup_apply.isEnabled()
    ap.cb_dedup.setChecked(True)
    qtbot.waitUntil(lambda: ap.b_cleanup_apply.isEnabled(), timeout=60_000)
    assert view._removed is not None  # the preview is drawn
    ap.b_cleanup_apply.click()
    # one step in the history, one edit per scan, and the points left the view
    assert len(doc.edits.steps()) == 1 and len(doc.edits.point_edits) == 2
    assert panel.history.count() == 1
    assert panel.history.item(0).text().startswith("Automatic clean-up: deleted about")
    assert panel.history.item(0).text().endswith("(duplicates)")
    assert not ap.cb_dedup.isChecked()  # done: the merge does not run it again
    assert not doc.project.settings["cleanup"]["dedup"]
    hidden = [view.project_points(i)[1] for i in range(2)]
    assert all(h.any() for h in hidden) and all(not h.all() for h in hidden)
    panel.undo()
    assert not doc.edits.point_edits
    assert not any(view.project_points(i)[1].any() for i in range(2))
    panel.redo()
    assert len(doc.edits.point_edits) == 2
    # ticking again looks only at what is left: far fewer duplicates now
    ap.cb_dedup.setChecked(True)
    qtbot.waitUntil(lambda: not ap.cleanup_info.text().startswith("Updating"), timeout=60_000)
    qtbot.waitUntil(lambda: ap._cleanup_thread is None, timeout=60_000)
    left = sum((~k).sum() for k in view._removed) if view._removed is not None else 0
    assert left < 0.5 * sum(h.sum() for h in hidden)
    win.doc.dirty = False
