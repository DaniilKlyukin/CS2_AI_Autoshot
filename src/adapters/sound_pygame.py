from pathlib import Path
from typing import Dict, Optional

import pygame as pg

from src.domain.ports import SoundPort


class PygameSoundBank(SoundPort):
    def __init__(self, sounds_dir: str):
        pg.mixer.init()
        self.sounds: Dict[str, Optional[pg.mixer.Sound]] = {}
        files = {
            "start": "program_start.mp3",
            "shot": "screen_shot.mp3",
            "on": "ON.wav",
            "off": "OFF.wav",
            "t": "terrorist.mp3",
            "ct": "counter_terrorist.mp3",
        }
        base = Path(sounds_dir)
        for key, filename in files.items():
            path = base / filename
            if path.exists():
                self.sounds[key] = pg.mixer.Sound(str(path))
            else:
                self.sounds[key] = None

    def play(self, name: str) -> None:
        snd = self.sounds.get(name)
        if snd is not None:
            try:
                snd.play()
            except Exception:
                pass
