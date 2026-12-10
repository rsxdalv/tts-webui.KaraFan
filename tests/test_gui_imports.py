"""
The wx GUI can't run in CI (no display, no wxPython wheel on Linux), but the move into karafan/ must not break
`KaraFan.pyw` : all its imports have to resolve. wx is replaced by a stub that accepts anything.
"""

import ast, importlib, os, sys, types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Anything:
    def __init__(self, *args, **kwargs): pass
    def __getattr__(self, name): return _Anything()
    def __call__(self, *args, **kwargs): return _Anything()


def _make_wx_stub(name):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__getattr__ = lambda attr: type(attr, (_Anything,), {}) if not attr.startswith("__") else (_ for _ in ()).throw(AttributeError(attr))
    return module


@pytest.fixture
def fake_wx(monkeypatch):
    for name in ("wx", "wx.adv", "wx.html", "wx.xrc", "wx.lib", "wx.lib.mixins", "wx.lib.mixins.listctrl"):
        monkeypatch.setitem(sys.modules, name, _make_wx_stub(name))
    for name in list(sys.modules):
        if name.startswith("karafan.Gui"):
            monkeypatch.delitem(sys.modules, name)


def test_karafan_pyw_imports_resolve(fake_wx):
    tree = ast.parse(open(os.path.join(ROOT, "KaraFan.pyw"), encoding="utf-8").read())

    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and "karafan" in ast.dump(n)]
    assert imports, "KaraFan.pyw should import the GUI from the karafan package"

    namespace = {}
    exec(compile(ast.Module(imports, []), "KaraFan.pyw", "exec"), namespace)

    # ... and what the script then uses from them exists
    assert hasattr(namespace["wx_Main"], "KaraFanForm")
    assert hasattr(namespace["wx_Error"], "Report")
    source = open(os.path.join(ROOT, "KaraFan.pyw"), encoding="utf-8").read()
    assert "Gui." not in source  # the old `Gui.wx_Main` namespace no longer exists


def test_gui_modules_import(fake_wx):
    for module in ("wx_Main", "wx_Window", "wx_Progress", "wx_Error", "wx_GPUtil"):
        importlib.import_module(f"karafan.Gui.{module}")


def test_gui_and_app_do_not_use_distutils():
    """distutils is gone in Python 3.12."""
    for base, _, files in os.walk(os.path.join(ROOT, "karafan")):
        for file in files:
            if file.endswith(".py"):
                assert "distutils" not in open(os.path.join(base, file), encoding="utf-8").read(), file


def test_gui_file_references_resolve(fake_wx):
    """wx_Main reads the version and the model list from files : the paths must exist."""
    from karafan import App
    from karafan.Gui import wx_Main

    assert os.path.isfile(App.__file__)
    assert os.path.isfile(os.path.join(App.DATA_DIR, "Models.csv"))
    assert os.path.isfile(os.path.join(ROOT, "images", "KaraFan.ico"))  # Project = repo root
    assert hasattr(wx_Main, "App_settings") and hasattr(wx_Main, "DATA_DIR")
