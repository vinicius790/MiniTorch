"""`tools/dev.py package`: o zip de código-fonte não pode conter ambientes virtuais, em nenhum nome."""

import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dev():
    spec = importlib.util.spec_from_file_location("dev_tool", ROOT / "tools" / "dev.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_excludes_virtualenv_with_any_name(tmp_path, monkeypatch):
    dev = _load_dev()
    project = tmp_path / "projeto"
    (project / "src").mkdir(parents=True)
    (project / "src" / "modulo.py").write_text("x = 1\n", encoding="utf-8")
    venv = project / ".v310"
    (venv / "Lib" / "site-packages").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = X\n", encoding="utf-8")
    (venv / "Lib" / "site-packages" / "pacote_falso.py").write_text("y = 2\n", encoding="utf-8")
    monkeypatch.setattr(dev, "ROOT", project)
    destino = dev.package()
    with zipfile.ZipFile(destino) as z:
        nomes = z.namelist()
    assert any(n.endswith("src/modulo.py") for n in nomes)
    assert not any(".v310" in n for n in nomes)
    assert not any("pyvenv.cfg" in n for n in nomes)


def test_package_keeps_corpus_readme_but_excludes_large_generated_arrays(tmp_path, monkeypatch):
    dev = _load_dev()
    project = tmp_path / "projeto"
    (project / "benchmark_data" / "generated").mkdir(parents=True)
    (project / "benchmark_data" / "README.md").write_text("guia\n", encoding="utf-8")
    (project / "benchmark_data" / "generated" / "large.npy").write_bytes(b"array")
    monkeypatch.setattr(dev, "ROOT", project)
    destination = dev.package()
    with zipfile.ZipFile(destination) as archive:
        names = archive.namelist()
    assert any(name.endswith("benchmark_data/README.md") for name in names)
    assert not any("benchmark_data/generated/" in name for name in names)
