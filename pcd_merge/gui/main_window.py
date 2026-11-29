"""The main window: menus, mode tabs, project tree on the left, the 3D view in
the middle, the current mode's settings on the right, and the task bar along
the bottom.

```
 File  Edit  View  Help
 PCD Merge  Office · saved      [ Align | Edit | Inspect | Model ]    Undo Redo
 +-------------+--------------------------------+-----------------+
 | PROJECT     |  view strip (camera, colour)   | SETTINGS for    |
 |  Scans      | [tools]  3D view               | the mode        |
 |  Parts ...  |      [N selected: Delete ...]  |                 |
 +-------------+--------------------------------+-----------------+
 status / progress / time left / Cancel
```

Keys 1-4 switch mode. The look (one dark theme) is in theme.py, the tool
buttons on the view in tool_rail.py.

Each panel is its own module so features can be built side by side.
"""

from __future__ import annotations

import os
import sys

import numpy as np

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QLabel, QMainWindow, QMessageBox,
                               QSizePolicy, QSplitter, QStackedWidget, QTabBar, QToolBar,
                               QWidget)

from .. import __version__
from ..files import already_merged, read_manifest
from ..flyscene import build_scene
from ..project import SUFFIX, ProjectError, from_manifest, is_project, recent_projects
from ..readers import find_scan_files, input_filter
from .align_panel import AlignPanel
from .save_dialog import ask_save_path
from .document import Document, load_clouds, load_files, sample_file, sample_missing
from .edit_panel import TOOL_KEYS as EDIT_KEYS
from .edit_panel import TOOL_LABELS, EditPanel
from .inspect_panel import InspectPanel
from .project_panel import ProjectPanel
from .view3d import HAVE_GL, View3D
from .tool_rail import SelectionBar, ToolRail
from .workers import TaskBar

MODES = ("Align", "Edit", "Inspect")
# Edit's tools, their names and keys (Measure is M, in the View menu)
TOOL_KEYS = tuple((k, label, EDIT_KEYS[k]) for k, label, _tip in TOOL_LABELS)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1440, 860)
        self.setAcceptDrops(True)
        self.doc = Document(self)

        self.tasks = TaskBar(self)
        self.statusBar().addWidget(self.tasks, 1)
        self.statusBar().setSizeGripEnabled(True)

        self.project_panel = ProjectPanel(self.doc)
        self.view = View3D(self.doc)
        self.align_panel = AlignPanel(self)
        self.edit_panel = EditPanel(self)
        self.inspect_panel = InspectPanel(self)
        self.right = QStackedWidget()
        for p in (self.align_panel, self.edit_panel, self.inspect_panel):
            self.right.addWidget(p)
        # Narrow enough for small or scaled-up screens: the panel scrolls if it must.
        self.right.setMinimumWidth(300)

        split = QSplitter()
        split.addWidget(self.project_panel)
        split.addWidget(self.view)
        split.addWidget(self.right)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 760, 400])
        split.setChildrenCollapsible(False)
        self.setCentralWidget(split)
        self.split = split
        self._walk_key = None  # what the kept walk-through scene was made from
        self._walk_scene = None

        self.modes = QTabBar()
        for m in MODES:
            self.modes.addTab(m)
        self.modes.setTabToolTip(0, "Get the scans into one frame, check the quality, merge "
                                    "and export.")
        self.modes.setTabToolTip(1, "Check and clean the scans: select points and delete or "
                                    "restore them.")
        self.modes.setTabToolTip(2, "Look at the site and measure it: distances, heights, "
                                    "slopes and coordinates, and screenshots.")
        self.modes.setExpanding(False)
        self.modes.setObjectName("modes")
        self.modes.setDrawBase(False)
        self.modes.currentChanged.connect(self._mode_changed)
        self._build_menus()
        self._build_top_bar()

        # wiring
        self.doc.changed.connect(self._doc_changed)
        self.doc.saved.connect(self._update_title)
        self.tasks.busy_changed.connect(self._update_buttons)
        self.project_panel.add_files.connect(self._add_dialog)
        self.project_panel.add_folder.connect(self._add_folder_dialog)
        self.project_panel.remove_scans.connect(self._remove_scans)
        self.project_panel.locate_scan.connect(self._locate)
        self.project_panel.open_export.connect(self._show_file)
        self.project_panel.export_toggled.connect(self.show_export)
        self.project_panel.remove_export.connect(self.doc.remove_export)
        self.project_panel.save_part.connect(self.save_part)
        self.project_panel.tree.itemSelectionChanged.connect(self.edit_panel.refresh)
        self.align_panel.status.connect(self.tasks.set_status)
        self.view.walk_requested.connect(self.walk_through)
        self.view.selection_changed.connect(self._update_buttons)
        self.view.measure_toggled.connect(self._measure_toggled)
        self.view.panels_toggled.connect(self.set_panels_hidden)
        self.view.walk_fallback.connect(lambda err: self.tasks.set_status(
            "The walk-through opened in a window of its own (it could not be drawn inside "
            f"this one: {err})."))

        # tools and the selection's buttons, floating on the 3D view
        self.rail = self.sel_bar = None
        if self.view.view is not None:
            self.rail = ToolRail(self, self.view.view)
            self.sel_bar = SelectionBar(self, self.view.view)
            self.view.b_measure.hide()  # the rail's ruler does it
            self.view.tool_changed.connect(self.rail.sync)
            self.view.measure_toggled.connect(self.rail.sync)
            self.modes.currentChanged.connect(self.rail.sync)
            self.view.selection_changed.connect(self.sel_bar.sync)
            self.modes.currentChanged.connect(self.sel_bar.sync)
            self.tasks.busy_changed.connect(self.sel_bar.sync)
            self.doc.changed.connect(self.rail.sync)
        self.view.walk_changed.connect(self._walk_changed)

        self.align_panel.load_settings()
        self._update_title()
        self._update_buttons()
        install_model_mode(self)
        # 1 2 3 4: the modes (not while walking, where 1-9 go to the scan positions)
        self.mode_keys = []
        for k in range(self.modes.count()):
            a = QAction(f"{self.modes.tabText(k)} mode", self)
            a.setShortcut(QKeySequence(str(k + 1)))
            a.triggered.connect(lambda _=False, i=k: self.modes.setCurrentIndex(i))
            self.addAction(a)
            self.mode_keys.append(a)
            tip = self.modes.tabToolTip(k)
            self.modes.setTabToolTip(k, f"{tip} Key: {k + 1}." if tip else f"Key: {k + 1}.")

    # ---------------------------------------------------------------- menus

    def _action(self, menu, text, slot, shortcut=None, tip=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setStatusTip(tip)
            a.setToolTip(tip)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._action(f, "New project", self.new_project, "Ctrl+N")
        self._action(f, "Open project…", self._open_dialog, "Ctrl+O")
        self.recent_menu = f.addMenu("Open recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self.a_close = self._action(f, "Close project", self.close_project, "Ctrl+F4",
                                    "Close this project (it is saved first) and start an "
                                    "empty one.")
        self.a_save = self._action(f, "Save project", self.save_project, "Ctrl+S",
                                   "Projects save themselves after every change once they "
                                   "have a folder.")
        self._action(f, "Save project as…", self.save_project_as, "Ctrl+Shift+S")
        f.addSeparator()
        self.a_add = self._action(f, "Add scans…", self._add_dialog, "Ctrl+I")
        self.a_folder = self._action(f, "Add folder of scans…", self._add_folder_dialog)
        self._action(f, "Open a merged cloud as a new project…", self._import_merged,
                     tip="Start a project from a cloud merged earlier (and its .json scan "
                         "list), to add new scans to it.")
        f.addSeparator()
        self.a_copy = self._action(f, "Copy scans into the project", self._copy_scans_in,
                                   tip="Copy every scan file into the project folder, so the "
                                       "project can be handed over on its own.")
        self.a_clear_cache = self._action(f, "Clear the project's cache", self._clear_cache,
                                          tip="Delete the cached previews; they are rebuilt "
                                              "when needed.")
        f.addSeparator()
        self._action(f, "Quit", self.close, "Ctrl+Q")

        e = mb.addMenu("&Edit")
        self.a_undo = self._action(e, "Undo edit", self.edit_panel.undo, "Ctrl+Z")
        self.a_redo = self._action(e, "Redo edit", self.edit_panel.redo, "Ctrl+Y")
        self.a_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        e.addSeparator()
        self.a_delete = self._action(e, "Delete selected points", self.edit_panel.delete_selection,
                                     "Del")
        self.a_restore = self._action(e, "Restore selected points",
                                      self.edit_panel.restore_selection)
        self.a_select_none = self._action(e, "Select nothing", self.edit_panel.clear_selection,
                                          "Ctrl+D")
        e.addSeparator()
        # One key per tool, also in the walk-through (W A S D, Q E C and Space
        # move there, so none of those). Pressing a tool's key again turns it
        # off; from another mode it switches to Edit first.
        for key, label, keys in TOOL_KEYS:
            self._action(e, f"Tool: {label}", lambda _=False, k=key: self._pick_tool(k), keys)
        self.edit_menu = e

        v = mb.addMenu("&View")
        self._action(v, "Reset view", self.view.fit, "Home")
        for k, name in enumerate(("Top", "Front", "Side"), start=1):
            self._action(v, f"{name} view", lambda _=False, i=k: (
                self.view.camera.setCurrentIndex(i), self.view._camera_preset()), f"Ctrl+{k}")
        self.a_walk = self._action(v, "Walk through", self.walk_through, "Ctrl+W")
        self.a_panels = self._action(v, "Hide side panels", lambda on: self.set_panels_hidden(on),
                                     "F11", "Hide the project list and the settings so the "
                                     "3D view fills the window (F11 again to show them).")
        self.a_panels.setCheckable(True)
        self.a_measure = self._action(v, "Measure", lambda: self.view.b_measure.click(), "M",
                                      "Click two points for a distance, or one for its "
                                      "coordinates (in every mode).")
        v.addSeparator()
        for k, m in enumerate(MODES):
            self._action(v, f"{m} mode", lambda _=False, i=k: self.modes.setCurrentIndex(i),
                         f"F{k + 2}")

        h = mb.addMenu("&Help")
        self._action(h, "User guide (online)", lambda: QDesktopServices.openUrl(
            QUrl("https://github.com/LeonSutliffe/PCD-Merge#readme")))
        self._action(h, "About PCD Merge", lambda: QMessageBox.about(
            self, "PCD Merge", f"PCD Merge {__version__}\n\nAlign, check and merge LiDAR scans."))

    def _build_top_bar(self):
        """The bar under the menus: the project's name on the left, the mode
        switch in the middle, undo and redo on the right."""
        bar = QToolBar("Modes")
        bar.setObjectName("topbar")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.toggleViewAction().setVisible(False)
        bar.setContextMenuPolicy(Qt.PreventContextMenu)
        app = QLabel("PCD Merge")
        app.setObjectName("appname")
        bar.addWidget(app)
        self.project_label = QLabel()
        self.project_label.setObjectName("projectname")
        bar.addWidget(self.project_label)
        for _ in range(2):
            spring = QWidget()
            spring.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            bar.addWidget(spring)
            if _ == 0:
                bar.addWidget(self.modes)
        self.a_undo.setText("Undo")
        self.a_redo.setText("Redo")
        bar.addAction(self.a_undo)
        bar.addAction(self.a_redo)
        self.addToolBar(Qt.TopToolBarArea, bar)
        self.top_bar = bar

    def _walk_changed(self, walking: bool):
        for a in self.mode_keys:
            a.setEnabled(not walking)

    def _fill_recent(self):
        self.recent_menu.clear()
        items = recent_projects()
        if not items:
            a = self.recent_menu.addAction("(none yet)")
            a.setEnabled(False)
        for p in items:
            a = self.recent_menu.addAction(os.path.basename(p))
            a.setToolTip(p)
            a.setStatusTip(p)
            a.triggered.connect(lambda _=False, path=p: self.open_project(path))

    # ---------------------------------------------------------------- state

    def _update_title(self):
        p = self.doc.project
        mark = " *" if self.doc.dirty and not p.saved else ""
        where = f" - {p.folder}" if p.saved else ""
        self.setWindowTitle(f"{p.name}{mark}{where} - PCD Merge {__version__}")
        if hasattr(self, "project_label"):
            state = "unsaved changes" if mark else ("saved" if p.saved else "not saved yet")
            self.project_label.setText(f"  {p.name}  ·  {state}")
        self.project_panel.refresh()

    def _mode_changed(self, i):
        self.right.setCurrentIndex(i)
        self.inspect_panel.activate(False)
        if i != 0:
            self.align_panel.manual.stop_picking()
        self.edit_panel.activate(i == 1)
        if i == 2:
            self.inspect_panel.activate(True)
        self._update_buttons()

    def _measure_toggled(self, on):
        """The Measure button above the view: measuring works in every mode."""
        if on:
            if self.modes.currentIndex() == 1:
                self.edit_panel.choose_tool(None)  # no selecting while measuring
            self.inspect_panel.start_measuring()
            if not self.inspect_panel.measuring():  # nothing to measure yet
                self.view.b_measure.setChecked(False)
        else:
            self.view.set_tool(None)

    def set_panels_hidden(self, hidden: bool) -> None:
        """Hide (or show again) the project list and the mode's settings, so
        the 3D view gets the whole width of the window."""
        hidden = bool(hidden)
        self.project_panel.setVisible(not hidden)
        self.right.setVisible(not hidden)
        self.a_panels.blockSignals(True)
        self.a_panels.setChecked(hidden)
        self.a_panels.blockSignals(False)
        self.view.set_panels_hidden(hidden)

    def panels_hidden(self) -> bool:
        return self.right.isHidden()

    def save_part(self, part_id: str):
        part = self.doc.part(part_id)
        if part is not None:
            self.align_panel.merge(part=part)

    def _pick_tool(self, key):
        """A tool's key: choose that tool, or turn it off if it is on."""
        if self.modes.currentIndex() != 1:
            if key is None:
                return
            self.modes.setCurrentIndex(1)  # the tools are Edit's
        elif key is not None and self.edit_panel.current_tool() == key:
            key = None  # pressed again: back to just moving
        self.edit_panel.choose_tool(key)
        if key is None and self.view.b_measure.isChecked():
            self.view.b_measure.setChecked(False)  # V also stops measuring
        name = dict((k, n) for k, n, _ in TOOL_KEYS)[key]
        self.tasks.set_status(f"Tool: {name}." if key else "No tool: the mouse moves the view.")

    def _update_buttons(self, *_):
        busy = self.tasks.busy
        self.project_panel.set_busy(busy)
        self.align_panel.update_buttons(busy)
        self.edit_panel.update_buttons(busy)
        self.inspect_panel.update_buttons(busy)
        editing = self.modes.currentIndex() == 1
        st = self.doc.edits
        self.a_undo.setEnabled(editing and not busy and st.can_undo())
        self.a_redo.setEnabled(editing and not busy and st.can_redo())
        sel = editing and not busy and bool(self.edit_panel.regions)
        self.a_delete.setEnabled(sel)
        self.a_restore.setEnabled(sel)
        self.view.update_controls(busy)
        for a in (self.a_add, self.a_folder):
            a.setEnabled(not busy)
        self.a_walk.setEnabled(not busy and bool(self.doc.scans) and HAVE_GL)
        if not busy:  # a walk-through being prepared was cancelled, or failed
            self.view.set_walk_preparing(False)
        self.a_measure.setEnabled(bool(self.doc.scans) and HAVE_GL)
        self.a_copy.setEnabled(not busy and self.doc.project.saved and bool(self.doc.scans))
        self.a_clear_cache.setEnabled(self.doc.project.saved)
        self.a_close.setEnabled(not busy and (self.doc.project.saved or bool(self.doc.scans)))

    def _doc_changed(self, what):
        if what in ("scans", "project"):
            self.forget_walk()
        if what == "scans":
            self.view.leave_walk()
            self.edit_panel.clear_selection()
            self.align_panel.scans_changed()
            self.view.update_controls(self.tasks.busy)
            self.view.redraw()
        elif what in ("visibility", "exports"):
            self.view.redraw()
            self.edit_panel.refresh()
        elif what == "parts":
            self.view.walk_edits_changed()
            self.edit_panel.refresh()
        elif what == "measurements":
            self.view.draw_measurements()
            self.inspect_panel.refresh()
        elif what == "edits":
            self.view.walk_edits_changed()
            self.edit_panel.edits_changed()
            self.align_panel.cleanup_changed()  # the preview leaves deleted points out
        elif what == "project":
            self.view.leave_walk()
            self.align_panel.load_settings()
            self.align_panel.manual.scans_changed()
            self.align_panel.cleanup_changed()
            self.edit_panel.clear_selection()
            self.edit_panel._height_set = False
            self.edit_panel.refresh()
            self.inspect_panel.refresh()
            self.view.update_controls(self.tasks.busy)
            if self.doc.aligned:
                self.view.show_aligned()
            self.view.fit()
        self._update_title()
        self._update_buttons()

    # ---------------------------------------------------------------- scans

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        dropped = [url.toLocalFile() for url in e.mimeData().urls()]
        projects = [p for p in dropped if is_project(p)]
        if projects:
            self.open_project(projects[0])
            return
        paths = find_scan_files(dropped)
        if paths:
            self.load_paths(paths)
        else:
            self.tasks.set_status("Only scans (PCD, PLY, LAS, LAZ, E57), folders of them or a "
                                  f"{SUFFIX} project can be dropped.")

    def _add_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add scans", "", input_filter())
        if paths:
            self.load_paths(paths)

    def _add_folder_dialog(self):
        path = QFileDialog.getExistingDirectory(self, "Add every scan in a folder")
        if path:
            paths = find_scan_files([path])
            if paths:
                self.load_paths(paths)
            else:
                self.tasks.set_status("No scans found in that folder.")

    def load_paths(self, paths, base: bool = False):
        """Read new scans (or, with ``base``, an earlier merged cloud) into the project."""
        if self.tasks.busy:
            return
        doc = self.doc
        if not base:
            known = {os.path.normcase(os.path.abspath(s.entry.path)) for s in doc.scans
                     if s.entry.scans_in_file == 1}
            paths = [p for p in paths if os.path.normcase(os.path.abspath(p)) not in known]
            if doc.base is not None:
                skipped = already_merged(read_manifest(doc.base.entry.path), paths)
                paths = [p for p in paths if p not in skipped]
                if skipped:
                    self.tasks.set_status(f"Skipped {len(skipped)} file(s) already in the "
                                          "merged cloud.")
        if not paths:
            return
        self.tasks.run(load_files, (paths, base), lambda payload: self._loaded(payload, base),
                       "Loading merged cloud…" if base else "Loading…")

    def _loaded(self, payload, base):
        loaded, errors = payload
        doc = self.doc
        had = doc.keys()
        loaded = [t for t in loaded if base or _key(t[0]) not in had]
        doc.add_loaded(loaded, base=base)
        if base and doc.base is not None:
            done = set(already_merged(read_manifest(doc.base.entry.path),
                                      [s.entry.path for s in doc.scans[1:]]))
            drop = [i for i, s in enumerate(doc.scans) if i and s.entry.path in done]
            if drop:
                doc.remove(drop)
        self.view.fit()
        if errors:
            QMessageBox.warning(self, "Some files could not be read", "\n".join(errors))
        n = len(doc.scans)
        if doc.base is not None and n < 2:
            self.tasks.set_status("Merged cloud loaded. Now add the new scans to append to it.")
        else:
            self.tasks.set_status(f"{n} scan(s) in the project. "
                                  + ("Press Align." if n >= 2 else "Add at least one more."))

    def _remove_scans(self, rows):
        if self.tasks.busy or not rows:
            return
        self.doc.remove(rows)

    def with_clouds(self, then, indices=None):
        """Run ``then()`` once the full clouds are loaded (after opening a
        project only previews are in memory)."""
        doc = self.doc
        need = doc.missing_clouds(indices)
        if not need:
            then()
            return
        missing = [doc.scans[i].name for i in need if doc.scans[i].entry.status() == "missing"]
        if missing:
            QMessageBox.warning(
                self, "PCD Merge", "These scans' files are missing: " + ", ".join(missing[:8])
                + ("…" if len(missing) > 8 else "")
                + ".\n\nDouble-click them in the project list to point to where they are now.")
            return

        def done(payload):
            clouds, errors = payload
            doc.set_clouds(clouds)
            if errors:
                QMessageBox.warning(self, "Some scans could not be read", "\n".join(errors))
                return
            then()

        self.tasks.run(load_clouds, ([(i, doc.scans[i].entry) for i in need],), done,
                       "Loading scans…")

    def _locate(self, i):
        e = self.doc.scans[i].entry
        ext = os.path.splitext(e.path)[1]
        path, _ = QFileDialog.getOpenFileName(
            self, f"Where is {os.path.basename(e.path)} now?", os.path.dirname(e.path),
            f"{os.path.basename(e.path)} (*{ext});;" + input_filter())
        if path:
            self.doc.relocate(i, path)
            self.doc.scans[i].cloud = None
            self.tasks.set_status(f"{os.path.basename(path)} found.")

    def _show_file(self, path):
        folder = os.path.dirname(path)
        if os.path.isdir(folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    # ---------------------------------------------------------------- walk-through

    def walk_through(self):
        doc = self.doc
        shown = [i for i, s in enumerate(doc.scans) if s.entry.visible]
        merged = [e["path"] for e in doc.project.exports
                  if e.get("visible") and os.path.isfile(e["path"])]
        if self.tasks.busy:
            QMessageBox.information(self, "PCD Merge", "Something is still running (see the "
                                    "bottom of the window). Try the walk-through when it "
                                    "has finished, or press Cancel.")
            return
        if not shown and not merged:
            QMessageBox.information(self, "PCD Merge", "Tick at least one scan or merged cloud "
                                    "in the list on the left to walk through it.")
            return
        aligned = self.view.aligned_shown()
        tfs = doc.transforms()
        key = self._walk_inputs(shown, aligned, tfs, merged)
        if key == self._walk_key and self._walk_scene is not None:
            # nothing changed since the last walk: back in at once, where it was left
            self._walk_ready(self._walk_scene, self._walk_title)
            return
        self.view.set_walk_preparing(True)
        self.with_clouds(lambda: self._walk_now(shown, aligned, tfs, merged, key), shown)

    def _walk_inputs(self, shown, aligned, tfs, merged):
        """What the walk-through scene is made from: while none of it changes,
        the scene is kept and re-used (building it can take minutes)."""
        doc = self.doc

        def stamp(path):
            try:
                st = os.stat(path)
                return path, st.st_mtime, st.st_size
            except OSError:
                return path, None, None

        return (tuple(doc.scans[i].entry.key for i in shown), aligned,
                tuple(tfs[i].tobytes() for i in shown) if aligned else (),
                tuple(stamp(p) for p in merged),
                # original positions of aligned scans leave deleted points out
                doc.edit_version if doc.aligned and not aligned else None)

    def forget_walk(self) -> None:
        """Drop the kept walk-through scene (it can be hundreds of MB)."""
        self._walk_key = self._walk_scene = None
        self.view.forget_walk()

    def _walk_now(self, shown, aligned, tfs, merged=(), key=None):
        clouds = [self.doc.scans[i].cloud for i in shown]
        transforms = [tfs[i] if aligned else np.eye(4) for i in shown]
        names = [c.name for c in clouds] + [os.path.basename(p) for p in merged]
        title = ("Walk through: " + ", ".join(names[:3])
                 + (f" and {len(names) - 3} more" if len(names) > 3 else ""))
        edits = self.doc.edit_snapshot()
        keys = [self.doc.scans[i].entry.key for i in shown]

        def done(scene):
            # edits and measurements live in the project frame (aligned)
            scene.project_frame = aligned or not self.doc.aligned
            self._walk_key, self._walk_scene, self._walk_title = key, scene, title
            self._walk_ready(scene, title)

        self.tasks.run(walk_scene, (clouds, transforms, [tfs[i] for i in shown], edits, keys,
                                    list(merged)),
                       done, "Preparing walk-through…")

    def _walk_ready(self, scene, title):
        self.view.set_walk_preparing(False)
        self.view.show_walk(scene, title)
        if self.view.walking:  # (otherwise it opened in its own window, which says so)
            self.tasks.set_status("Walk-through: click into the view, then use W A S D and "
                                  "the mouse. Esc or Leave walk-through to go back.")

    # ---------------------------------------------------------------- browser walk-through

    def make_browser_walk(self, max_points: int, path: str | None = None):
        """Save a walk-through that opens in a web browser (webview.py): the
        ticked scans, aligned, without deleted points, plus ticked merged
        clouds, and the visible measurements."""
        doc = self.doc
        if self.tasks.busy:
            QMessageBox.information(self, "PCD Merge", "Something is still running (see the "
                                    "bottom of the window). Try again when it has finished.")
            return
        shown = [i for i, s in enumerate(doc.scans) if s.entry.visible]
        merged = [e["path"] for e in doc.project.exports
                  if e.get("visible") and os.path.isfile(e["path"])]
        if not shown and not merged:
            QMessageBox.information(self, "PCD Merge", "Tick at least one scan or merged cloud "
                                    "in the list on the left: the browser walk-through shows "
                                    "what is ticked.")
            return
        if path is None:
            path, _ = ask_save_path(self, "Save browser walk-through",
                                    f"{doc.project.name} walk-through.html",
                                    "Web page (*.html)", doc=doc)
            if not path:
                return
            if not path.lower().endswith((".html", ".htm")):
                path += ".html"
        tfs = doc.transforms()
        title = doc.project.name or "Walk-through"
        measurements = [m for m in doc.measurements if m.visible]

        def run():
            from ..webview import browser_walk_job

            clouds = [doc.scans[i].cloud for i in shown]
            self.tasks.run(browser_walk_job,
                           (clouds, [tfs[i] for i in shown], doc.edit_snapshot(),
                            [doc.scans[i].entry.key for i in shown], merged, path, max_points,
                            title, measurements, __version__),
                           self._browser_walk_done, "Making the browser walk-through…")

        self.with_clouds(run, shown)

    def _browser_walk_done(self, payload):
        path, size, points = payload
        self.tasks.set_status(f"Saved the browser walk-through ({points / 1e6:.1f} million points, "
                              f"{size / 1e6:.0f} MB) to {path}")
        box = QMessageBox(QMessageBox.Information, "Browser walk-through",
                          f"Saved {os.path.basename(path)} ({size / 1e6:.0f} MB).\n\n"
                          "Double-click it to open it in a web browser, or send it to anyone: "
                          "it needs no app and no internet.", parent=self)
        b_open = box.addButton("Open it now", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is b_open:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    # ---------------------------------------------------------------- projects

    def _confirm_discard(self) -> bool:
        """Before replacing an unsaved project that has work in it."""
        doc = self.doc
        if doc.project.saved or not doc.scans or not doc.dirty:
            if doc.project.saved and doc.dirty:
                doc.save()
            return True
        ans = QMessageBox.question(
            self, "PCD Merge", "Save this project first? Otherwise the list of scans and the "
            "alignment are lost (the scan files are never changed).",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if ans == QMessageBox.Save:
            return self.save_project_as()
        return ans == QMessageBox.Discard

    def new_project(self):
        if self.tasks.busy or not self._confirm_discard():
            return
        self.doc.new()
        self.tasks.set_status("New project. Add scans to start.")

    def close_project(self):
        if self.tasks.busy or not self._confirm_discard():
            return
        name = self.doc.project.name
        self.doc.new()
        self.tasks.set_status(f"{name} closed. Open a project or add scans to start a new one.")

    def show_export(self, path: str, on: bool = True):
        """Show or hide a merged cloud in the view (its preview is read once,
        streamed, then kept in the project's cache)."""
        self.doc.set_export_visible(path, on)
        if not on or (self.doc.cached_export_sample(path) is not None
                      and path in self.doc.export_attrs):
            self.view.redraw()
            return
        if not os.path.isfile(path):
            self.tasks.set_status(f"{os.path.basename(path)} is no longer there.")
            return

        def done(payload):
            p, xyz, attrs = payload
            self.doc.set_export_sample(p, xyz, attrs)
            self.tasks.set_status(f"Showing {os.path.basename(p)}.")

        if not self.tasks.run(sample_file, (path,), done, "Reading the merged cloud…"):
            self.doc.set_export_visible(path, False)

    def _open_dialog(self):
        path = QFileDialog.getExistingDirectory(
            self, f"Open a project (a {SUFFIX} folder)", "",
            QFileDialog.ShowDirsOnly)
        if path:
            self.open_project(path)

    def open_project(self, path):
        if self.tasks.busy or not self._confirm_discard():
            return
        try:
            self.doc.open(path)
        except ProjectError as e:
            QMessageBox.warning(self, "PCD Merge", str(e))
            return
        problems = self.doc.project.check_scans()
        if problems:
            missing = [s.name for s, st in problems if st == "missing"]
            changed = [s.name for s, st in problems if st == "changed"]
            msg = []
            if missing:
                msg.append("These scans' files are missing (moved or deleted): "
                           + ", ".join(missing[:10]) + ("…" if len(missing) > 10 else "")
                           + ". Double-click them in the project list to point to them.")
            if changed:
                msg.append("These files changed since they were added, so the saved "
                           "alignment may not fit them: " + ", ".join(changed[:10]))
            QMessageBox.warning(self, "PCD Merge", "\n\n".join(msg))
        self.tasks.set_status(f"Opened {self.doc.project.name}.")
        need = [(i, s.entry) for i, s in enumerate(self.doc.scans)
                if (not len(s.sample) or s.attrs is None) and s.entry.status() != "missing"]
        if need:
            self.tasks.run(sample_missing, (need,), self._sampled, "Reading previews…")

    def _sampled(self, samples):
        self.doc.set_samples(samples)
        self.view.fit()
        self.tasks.set_status(f"Opened {self.doc.project.name}.")

    def save_project(self) -> bool:
        if self.doc.project.saved:
            ok = self.doc.save()
            self.tasks.set_status("Project saved." if ok else "The project could not be saved.")
            return ok
        return self.save_project_as()

    def save_project_as(self) -> bool:
        start = ""
        if self.doc.scans:
            start = os.path.join(os.path.dirname(self.doc.scans[0].entry.path), "Site" + SUFFIX)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save project as", start, f"PCD Merge project (*{SUFFIX})")
        if not path:
            return False
        try:
            self.doc.save_as(path)
        except (ProjectError, OSError) as e:
            QMessageBox.warning(self, "PCD Merge", str(e))
            return False
        self.tasks.set_status(f"Project saved to {self.doc.project.folder}. From now on it "
                              "saves itself after every change.")
        return True

    def _import_merged(self):
        if self.tasks.busy or not self._confirm_discard():
            return
        merged, _ = QFileDialog.getOpenFileName(self, "Merged cloud", "", input_filter())
        if not merged:
            return
        start = os.path.splitext(merged)[0] + SUFFIX
        path, _ = QFileDialog.getSaveFileName(self, "New project for it", start,
                                              f"PCD Merge project (*{SUFFIX})")
        if not path:
            return
        try:
            project = from_manifest(merged, path)
        except (ProjectError, OSError, ValueError) as e:
            QMessageBox.warning(self, "PCD Merge", str(e))
            return
        self.open_project(project.folder)
        self.tasks.set_status("Merged cloud opened as a project. Add the new scans and press "
                              "Align; the merged cloud stays where it is.")

    def _copy_scans_in(self):
        doc = self.doc

        def copy(progress):
            doc.project.copy_scans_in(progress)

        def done(_):
            doc.touch("scans")
            self.tasks.set_status("Scans copied into the project folder.")

        self.tasks.run(copy, (), done, "Copying scans…")

    def _clear_cache(self):
        self.doc.project.clear_cache()
        self.tasks.set_status("Cache cleared. Previews are rebuilt the next time the project "
                              "opens.")

    def closeEvent(self, e):
        if not self._confirm_discard():
            e.ignore()
            return
        self.view.leave_walk()
        self.align_panel.shutdown()
        self.tasks.wait()
        super().closeEvent(e)


def install_model_mode(win) -> None:
    """Model mode (CAD geometry from the scans) is an optional add-on that
    lives in ``pcd_merge/cad``. Deleting that folder removes it; the app
    runs on without it (see docs/model-mode.md)."""
    try:
        from ..cad.gui import install
    except ImportError:
        return
    install(win)


def walk_scene(clouds, transforms, edit_transforms, edits, keys, merged=(), *, progress):
    """The walk-through's scene. Deleted points and hidden parts are not
    left out but hidden (:class:`~pcd_merge.flyscene.SceneEdits`), so edits
    made, undone or restored while walking show at once. ``merged`` are
    merged clouds shown in the view (files, already in the project frame),
    walked through with the scans; edits don't apply to them."""
    from ..flyscene import SceneEdits

    same_frame = all(np.allclose(a, b) for a, b in zip(transforms, edit_transforms))
    if edits is not None and not same_frame:
        # Original positions of aligned scans: the edits (project frame) are
        # not where these points are drawn, so leave the points out as before.
        from ..edits import filter_clouds

        progress("Leaving out deleted points", 0.0)
        clouds = filter_clouds(clouds, edit_transforms, edits, keys)
        if edits.parts:  # only the visible parts
            vis = [p for p in edits.parts if p.visible]
            clouds = [_in_parts(c, t, vis) for c, t in zip(clouds, edit_transforms)]
    clouds, transforms = list(clouds), list(transforms)
    if merged:
        from ..readers import read_cloud

        for k, path in enumerate(merged):
            msg = f"Loading {os.path.basename(path)}"
            clouds.append(read_cloud(path, progress=lambda f, m=msg, k=k: progress(
                m, 0.3 * (k + f) / len(merged))))
            transforms.append(np.eye(4))
    scene = build_scene(clouds, transforms, progress=progress)
    scene.scan_keys = list(keys) + [None] * len(merged)
    if same_frame:
        progress("Applying the edits", 0.97)
        scene.edits = SceneEdits(scene)
        scene.edits.update(edits)
        scene.edits.apply()
    return scene


def _in_parts(cloud, t, parts):
    from ..edits import project_xyz
    from ..pcd_io import PointCloud

    xyz = project_xyz(cloud.data, t)
    keep = np.zeros(len(xyz), dtype=bool)
    for p in parts:
        keep |= p.contains(xyz)
    return cloud if keep.all() else PointCloud(cloud.data[keep], cloud.path, cloud.viewpoint,
                                               dict(cloud.extra))


def _key(cloud) -> str:
    p = os.path.normcase(os.path.abspath(cloud.path))
    return f"{p}#{cloud.extra['scan_index']}" if cloud.extra.get("scans_in_file", 1) > 1 else p


def install_error_handler() -> None:
    """Show unexpected errors instead of failing silently (the Windows app has
    no console), and keep them in error.log next to the settings."""
    import time
    import traceback

    from ..project import config_dir

    showing = []

    def hook(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        sys.__stderr__ and sys.__stderr__.write(text)
        log = ""
        try:
            log = os.path.join(config_dir(), "error.log")
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} PCD Merge {__version__}\n")
                f.write(text)
        except OSError:
            log = ""
        if showing or QApplication.instance() is None:
            return
        showing.append(1)
        try:
            box = QMessageBox(QMessageBox.Critical, "PCD Merge",
                              f"Something went wrong: {kind.__name__}: {value}")
            box.setInformativeText("Please send the details below (or the file "
                                   f"{log}) to get it fixed." if log else
                                   "Please send the details below to get it fixed.")
            box.setDetailedText(text)
            box.exec()
        finally:
            showing.clear()

    sys.excepthook = hook


def fit_to_screen(win) -> None:
    """Start no bigger than the screen (with Windows display scaling a 1440 px
    wide window can be wider than the screen, cutting off the right panel and
    the progress bar)."""
    screen = win.screen() or QApplication.primaryScreen()
    if screen is None:
        return
    avail = screen.availableGeometry()
    w = min(win.width(), avail.width())
    h = min(win.height(), avail.height() - 40)  # room for the title bar
    win.resize(max(w, win.minimumSizeHint().width()), max(h, 400))
    if win.width() > avail.width() or win.height() > avail.height():
        win.showMaximized()


def run(argv=None) -> int:
    args = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(args)
    app.setApplicationName("PCD Merge")
    from . import theme

    theme.apply(app)
    from ..startup import before_main_window

    if before_main_window(app):
        return 0  # installing or updating; the new copy starts by itself
    install_error_handler()
    win = MainWindow()
    fit_to_screen(win)
    win.show()
    rest = args[1:]
    projects = [a for a in rest if is_project(a)]
    if projects:
        win.open_project(projects[0])
    else:
        files = find_scan_files([a for a in rest if os.path.isfile(a)])
        if files:
            win.load_paths(files)
    return app.exec()
