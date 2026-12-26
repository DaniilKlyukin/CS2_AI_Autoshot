import tkinter as tk
from tkinter import ttk
from typing import Callable

from src.application.assist_service import AssistService
from src.application.radar_service import RadarService
from src.domain.models import AppConfig
from src.domain.ports import (
    AudioLoopbackPort,
    DebugViewPort,
    InputPort,
    ScreenGrabberPort,
    ShellPort,
)
from src.ui.overlays.box_overlay import BoxOverlay
from src.ui.overlays.hud_overlay import HudOverlay
from src.ui.overlays.radar_overlay import RadarOverlay
from src.ui.tabs.dataset_tab import DatasetTab
from src.ui.tabs.hotkeys_tab import HotkeysTab
from src.ui.tabs.main_tab import MainTab
from src.ui.tabs.radar_tab import RadarTab
from src.ui.tabs.training_tab import TrainingTab
from src.ui.tabs.video_tab import VideoTab


class TargetAssistAppWindow:
    def __init__(
        self,
        cfg: AppConfig,
        config_path: str,
        save_config: Callable[[], None],
        autoshot: AssistService,
        radar: RadarService,
        input_port: InputPort,
        debug_view: DebugViewPort,
        shell: ShellPort,
        grabber: ScreenGrabberPort,
        audio_port: AudioLoopbackPort,
    ):
        self.cfg = cfg
        self.config_path = config_path
        self.save_config = save_config
        self.autoshot = autoshot
        self.radar = radar
        self.input_port = input_port
        self.debug_view = debug_view
        self.shell = shell
        self.grabber = grabber
        self.audio_port = audio_port

        self.root = tk.Tk()
        self.root.title(" AI TargetAssist — Панель управления")
        self.root.geometry("740x650")
        self.root.minsize(700, 600)
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._last_panel_visible = True
        self._last_radar_enabled = cfg.sound_radar.enabled

        self.hud = HudOverlay(self.root, cfg.ui)
        self.box_overlay = BoxOverlay(self.root, grabber.region)
        self.radar_overlay = RadarOverlay(self.root, cfg.sound_radar)

        if cfg.sound_radar.enabled:
            self.radar.start()

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=8, pady=8)

        tab_main = ttk.Frame(nb, padding=10)
        tab_data = ttk.Frame(nb, padding=10)
        tab_video = ttk.Frame(nb, padding=10)
        tab_train = ttk.Frame(nb, padding=10)
        tab_keys = ttk.Frame(nb, padding=10)
        tab_radar = ttk.Frame(nb, padding=10)

        nb.add(tab_main, text="Управление")
        nb.add(tab_data, text="Сбор и разметка")
        nb.add(tab_video, text="Видео")
        nb.add(tab_train, text="Обучение")
        nb.add(tab_keys, text="Клавиши и HUD")
        nb.add(tab_radar, text="Радар")

        self.tab_main = MainTab(tab_main, cfg, autoshot, self._save_config)
        self.tab_data = DatasetTab(tab_data, cfg, autoshot, shell, self._save_config)
        self.tab_video = VideoTab(tab_video, cfg, self._save_config)
        self.tab_train = TrainingTab(tab_train, cfg, self._make_train_service(), shell, autoshot.reload_detector)
        self.tab_keys = HotkeysTab(
            tab_keys, cfg.hotkeys, cfg.ui,
            self._make_binder(), input_port,
            self._reset_hotkeys, self._on_hotkeys_changed, self._save_config,
        )
        self.tab_radar = RadarTab(tab_radar, cfg.sound_radar, radar, autoshot.toggle_radar, self.radar_overlay, self._save_config)

    def _make_train_service(self):
        from src.application.training_service import TrainingService
        return TrainingService(self.cfg.train, model_img_size=self.cfg.model.img_size)

    def _make_binder(self):
        from src.application.hotkey_binder import HotkeyBinder
        return HotkeyBinder(self.input_port)

    def _save_config(self):
        self.save_config()

    def _on_hotkeys_changed(self, new_hk):
        self.cfg.hotkeys = new_hk

    def _reset_hotkeys(self):
        self.tab_keys._reset()

    def _poll_status(self):
        st = self.autoshot.get_status()

        if st.panel_visible != self._last_panel_visible:
            self._last_panel_visible = st.panel_visible
            if st.panel_visible:
                self.root.deiconify()
                self.root.lift()
            else:
                self.root.withdraw()

        self.tab_main.sync_status(st)
        self.tab_data.sync_record_info(st.recorded_count)

        self.hud.sync(st, self.cfg.hotkeys)
        self.box_overlay.sync(
            st.show_boxes,
            getattr(st, "tracks", []),
            st.target_class,
            st.model_loaded,
        )

        if st.radar_visible != self._last_radar_enabled:
            self._last_radar_enabled = st.radar_visible
            self.cfg.sound_radar.enabled = st.radar_visible
            if st.radar_visible:
                self.radar.start()
            else:
                self.radar.stop()

        snapshot = self.radar.get_state()
        if st.radar_visible:
            self.radar_overlay.sync(True, snapshot.levels, snapshot.shape)
            self.tab_radar.sync(st.radar_visible, snapshot.levels, snapshot.shape)
        else:
            self.radar_overlay.sync(False, [], "circle")
            self.tab_radar.sync(st.radar_visible, [], "circle")

        self.root.after(25, self._poll_status)

    def _on_close(self):
        try:
            self.autoshot.stop()
            self.radar.stop()
            self.cfg.sound_radar.enabled = self.autoshot.get_status().radar_visible
            self.cfg.ui.hud_visible = self.autoshot.get_status().hud_visible
            self.save_config()
        except Exception:
            pass
        finally:
            try:
                self.debug_view.close()
            except Exception:
                pass
            try:
                self.root.quit()
            except Exception:
                pass
            try:
                self.root.destroy()
            except Exception:
                pass

    def run(self):
        self.autoshot.start()
        self.root.after(25, self._poll_status)
        self.root.mainloop()
