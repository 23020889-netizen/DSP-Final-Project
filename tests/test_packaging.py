"""The demo package must hold every module the app imports and a usable list of pins."""

import ast
from zipfile import ZipFile

import launch
import package
from records import PROJECT_DIR


def test_package_is_self_contained():
    files = package.contents()
    assert all(path.is_file() for path in files.values())
    local = {p.stem for p in (PROJECT_DIR / "scripts").glob("*.py")}
    for name in files:
        if not name.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(files[name].read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module]
                if node.module == "src":
                    modules = [f"src.{alias.name}" for alias in node.names]
            else:
                continue
            for module in modules:
                if module.startswith("src."):
                    assert module.replace(".", "/") + ".py" in files, (name, module)
                elif module in local:
                    assert f"scripts/{module}.py" in files, (name, module)


def test_archive_launchers(tmp_path):
    names = ["NeuroScope.bat", "neuroscope.sh", ".streamlit/config.toml"]
    files = {n: PROJECT_DIR / n for n in names}
    with ZipFile(package.build(tmp_path / "dist/a.zip", files)) as z:
        assert z.namelist() == ["NeuroScope/" + n for n in names]
        bat, sh = z.read("NeuroScope/" + names[0]), z.read("NeuroScope/" + names[1])
        assert bat.count(b"\n") == bat.count(b"\r\n") > 0 and b"\r" not in sh
        assert z.getinfo("NeuroScope/neuroscope.sh").external_attr >> 16 == 0o755


def test_pins_for_each_platform():
    lock = (PROJECT_DIR / "requirements.lock").read_text(encoding="utf-8")
    assert launch.requirements(False) == lock and "+cpu" in lock
    assert launch.TORCH_CPU in lock
    pypi = launch.requirements(True).splitlines()
    assert "torch==2.10.0" in pypi and not any(v.startswith("--") for v in pypi)
    assert len(pypi) == len(lock.splitlines()) - 1


def test_launcher_skips_a_busy_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert launch.free_port(s.getsockname()[1]) > s.getsockname()[1]
