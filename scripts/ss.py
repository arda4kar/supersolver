"""Launcher used by the skill. Finds a Python that has the dependencies, then runs the CLI.

    python ss.py setup [folder]   create a private environment (default ~/.supersolver/venv)
    python ss.py <command> ...    see: python ss.py --help
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME_ENV = Path.home() / ".supersolver" / "venv"


def python_of(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["setup"]:
        env = Path(args[1]).resolve() if len(args) > 1 else HOME_ENV
        if not python_of(env).exists():
            subprocess.check_call([sys.executable, "-m", "venv", str(env)])
        subprocess.check_call([str(python_of(env)), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(ROOT / "requirements.txt")])
        extra = subprocess.call([str(python_of(env)), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(ROOT / "requirements-speed.txt")])
        if extra:
            print("The optional speed packages could not be installed; everything still works, large routing problems are solved less well.")
        print(f"Ready: {env}")
        return 0
    custom = os.environ.get("SUPERSOLVER_PYTHON")
    options = [Path(custom)] if custom else [python_of(ROOT / ".venv"), python_of(HOME_ENV)]
    python = next((str(p) for p in options if p.exists()), sys.executable)
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    return subprocess.call([python, "-m", "supersolver", *args], env={**os.environ, "PYTHONPATH": path, "PYTHONIOENCODING": "utf-8"})


if __name__ == "__main__":
    sys.exit(main())
