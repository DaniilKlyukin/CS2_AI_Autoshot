import os
import subprocess
from pathlib import Path

from src.domain.ports import ShellPort


class WinShellAdapter(ShellPort):
    def open_folder(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        os.startfile(str(p.resolve()))

    def launch(self, exe: str) -> None:
        if not exe or not Path(exe).exists():
            raise FileNotFoundError(f"Файл не найден: {exe}")
        subprocess.Popen([exe])
