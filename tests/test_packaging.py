"""Packaging : the things that broke when the code was moved under karafan/."""

import os, re, subprocess, sys

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_versions_are_consistent():
    import karafan
    from karafan import App

    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]

    first_line = open(App.__file__).readline()  # parsed by the GUI & the Colab updater
    assert project["version"] == karafan.__version__ == App.__version__
    assert re.match(r"# Version \d+\.\d+", first_line)
    assert first_line.split()[-1] in karafan.__version__


def test_data_files_are_inside_the_package_and_declared():
    from karafan.App import DATA_DIR

    assert os.path.commonpath([DATA_DIR, os.path.join(ROOT, "karafan")]) == os.path.join(ROOT, "karafan")
    for name in ("Models.csv", "model_2_stem_full_band_8k.yaml"):
        assert os.path.isfile(os.path.join(DATA_DIR, name))

    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        setuptools = tomllib.load(f)["tool"]["setuptools"]
    assert "karafan.Data" in setuptools["packages"]
    assert set(setuptools["package-data"]["karafan.Data"]) >= {"*.csv", "*.yaml"}
    # every sub-package that exists must be declared, or it's missing from the wheel
    for sub in ("App", "Gui", "Data"):
        assert os.path.isfile(os.path.join(ROOT, "karafan", sub, "__init__.py"))
        assert f"karafan.{sub}" in setuptools["packages"]


def test_python_requirement_allows_only_pythons_with_match_statement():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        assert tomllib.load(f)["project"]["requires-python"] == ">=3.10"


def test_dependencies_dont_include_gui_or_unused_packages():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        deps = " ".join(tomllib.load(f)["project"]["dependencies"]).lower()
    for name in ("wxpython", "configparse", "ipywidgets", "psutil", "gputil"):
        assert name not in deps
    assert "torch" in deps and "onnxruntime" in deps


def test_removed_docs_stay_removed():
    for name in ("INSTALL.md", "CONVERSION_SUMMARY.md"):
        assert not os.path.exists(os.path.join(ROOT, name))


def test_import_karafan_is_light():
    """`import karafan` must not pull torch / onnxruntime (only karafan.api does)."""
    code = "import sys, karafan, karafan.App; assert 'torch' not in sys.modules and 'onnxruntime' not in sys.modules"
    subprocess.run([sys.executable, "-I", "-c", code], check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})


def test_no_stale_absolute_imports_of_the_old_layout():
    """`import App.x` / `import Gui.x` only worked when the repo root had App/ and Gui/ folders."""
    import ast

    bad = []
    for base, _, files in os.walk(os.path.join(ROOT, "karafan")):
        for file in files:
            if not file.endswith(".py"):
                continue
            path = os.path.join(base, file)
            for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                        [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
                bad += [(os.path.relpath(path, ROOT), n) for n in names if n.split(".")[0] in ("App", "Gui", "Data")]
    assert not bad
