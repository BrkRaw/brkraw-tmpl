"""What the two files of window tests share: the viewer, its stand-in scan and the fixtures."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")
pytest.importorskip("brkraw_viewer")

from tkinter import font as tkfont  # noqa: E402

from brkraw_viewer.app.controller import viewer as viewer_module  # noqa: E402
from brkraw_viewer.app.controller.viewer import ViewerController  # noqa: E402
from brkraw_viewer.app.services import memory_limit, viewer_config  # noqa: E402
from brkraw_viewer.app.workers import convert_worker  # noqa: E402
from brkraw_viewer.app.workers.protocol import LoadVolumeRequest  # noqa: E402
from brkraw_viewer.ui.main import MainWindow  # noqa: E402
from brkraw_viewer.ui.tabs.extensions import window as extensions  # noqa: E402

from brkraw_tmpl import AtlasSource, register, window  # noqa: E402

PHANTOM = np.arange(12 * 10 * 8 * 2, dtype=np.float32).reshape(12, 10, 8, 2)


class _Scan:
    image_info = {1: {"num_cycles": 2, "dataobj": None}}

    def __init__(self):
        self.avail = {1: SimpleNamespace(file_visu_pars={})}

    def get_dataobj(self, reco_id, axis=None, frames=None, **kwargs):
        if frames is None:
            return PHANTOM.copy()
        start, stop = frames.split(":")
        return PHANTOM[..., int(start): int(stop or 2)].copy()


class Gui:
    def __init__(self, root, main, ctrl, tmp_path):
        self.root, self.main, self.ctrl = root, main, ctrl
        self.tmp_path = tmp_path
        self.api = ctrl.viewer_api
        self.top = None

    def pump(self, cond=lambda: True, limit=30.0):
        end = time.monotonic() + limit
        while True:
            self.root.update()
            if cond():
                return
            assert time.monotonic() < end, "timed out"
            time.sleep(0.01)

    @property
    def session(self):
        return window._SESSIONS[self.api]

    def idle(self):
        self.pump(lambda: not self.session.work.busy and not self.session.panel._refresh_wanted)
        self.root.update()

    def panel(self):
        self.top = self.main.extensions.open("Templates")
        assert self.top is not None
        panel = next(c for c in self.top.winfo_children() if isinstance(c, window.TemplatePanel))
        self.idle()
        return panel

    def layers(self):
        return [info.name for info in self.api.layers.list_layers()]

    def load_scan(self, monkeypatch):
        """A scan of an open dataset, loaded as the viewer loads it; the worker is in-process."""
        scan = _Scan()
        monkeypatch.setattr(convert_worker, "_get_loader", lambda path: object())
        monkeypatch.setattr(convert_worker, "_ensure_hook_state", lambda loader, sid, enable_hook: scan)
        monkeypatch.setattr(convert_worker, "_frame_axis_number", lambda s, r: 3)
        monkeypatch.setattr(convert_worker, "_resolve_affine_for_space", lambda s, **kw: np.eye(4))
        ctrl = self.ctrl
        ctrl.state.dataset.path = self.tmp_path / "study"
        ctrl.state.dataset.is_open = True
        ctrl.state.dataset.selected_scan_id = 1
        ctrl.state.dataset.selected_reco_id = 1
        ctrl._resolve_cycle_frames = lambda: 2
        self.main.tabs.select_tab("Viewer")
        self.root.update()
        ctrl._request_viewer_volume()
        self.pump(lambda: ctrl._viewer_volume is not None)


def _close_root(root):
    for job in root.tk.splitlist(root.tk.call("after", "info")):
        root.tk.call("after", "cancel", job)
    root.destroy()
    if getattr(tk, "_default_root", None) is root:
        tk._default_root = None


def _no_dialog(*args, **kwargs):
    raise AssertionError("a dialog that was not expected")


@pytest.fixture
def start(monkeypatch, tmp_path, library):
    """Make the viewer; ``scale`` is the screen scaling."""
    roots = []
    cfg = viewer_config.default_viewer_config()
    monkeypatch.setattr(viewer_module, "load_viewer_config", lambda root=None: cfg)
    monkeypatch.setattr(memory_limit, "installed_memory", lambda: (64 * 1024**3, False))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(viewer_module.brkapi.hook, "resolve_hook", lambda name: {})
    monkeypatch.setattr(extensions, "load_viewer_hooks", lambda: [window.TemplateHook(library)])
    for name in ("askopenfilename", "askopenfilenames", "askdirectory"):
        monkeypatch.setattr(window.filedialog, name, _no_dialog)
    monkeypatch.setattr(window.messagebox, "askyesno", _no_dialog)
    for store in (convert_worker._meta_cache, convert_worker._held_recos, convert_worker._held_scans,
                  convert_worker._held_hook_keys, convert_worker._held_hook_data):
        store.clear()

    def make(scale=1.0):
        from brkraw_viewer.ui import assets

        assets._load_icon_cached.cache_clear()
        root = tk.Tk()
        roots.append(root)
        root.geometry("1280x900+0+0")
        if scale != 1.0:
            root.tk.call("tk", "scaling", scale * 96 / 72)
            for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkFixedFont"):
                font = tkfont.nametofont(name, root=root)
                if int(font.cget("size")) < 0:  # pixels do not follow the scaling
                    font.configure(size=int(round(int(font.cget("size")) * scale)))
        ctrl = ViewerController()

        def submit(request):
            if isinstance(request, LoadVolumeRequest):
                out = []
                convert_worker._process_load_volume(request, SimpleNamespace(put=out.append))
                ctrl._on_volume_result(out[0])

        ctrl._worker = SimpleNamespace(submit=submit, log_queue=None, check_results=lambda: None)
        main = MainWindow(root, ctrl)
        root.update()
        return Gui(root, main, ctrl, tmp_path)

    yield make
    for root in roots:
        _close_root(root)


@pytest.fixture
def two_atlases(inputs, library):
    first = AtlasSource(*inputs["atlases"][0])
    second = AtlasSource("second", first.image, first.labels)
    return register(
        "ada", "mouse", inputs["image"], mask=inputs["mask"], atlases=[first, second], root=library
    )


def _open_ada(gui, panel):
    panel.choose(("mouse", "ada", "1"))
    gui.root.update()
    panel.buttons["open"].invoke()
