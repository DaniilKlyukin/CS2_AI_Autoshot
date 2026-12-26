import sys

from src.adapters.audio_wasapi import WasapiLoopbackAdapter
from src.adapters.capture_screen import ScreenCapture
from src.adapters.config_yaml import load_config, save_config
from src.adapters.debug_window_cv import CvDebugWindow
from src.adapters.detector_yolo import create_yolo_detector
from src.adapters.input_win import WinInputAdapter
from src.adapters.media_store import MediaStore
from src.adapters.shell_win import WinShellAdapter
from src.adapters.sound_pygame import PygameSoundBank
from src.application.assist_service import AssistService
from src.application.radar_service import RadarService
from src.ui.app_window import TargetAssistAppWindow
from src.ui.win32_helpers import enable_dpi_awareness


def build_app():
    enable_dpi_awareness()
    cfg = load_config("config.yaml")

    grabber = ScreenCapture(
        fov_crop_ratio=cfg.capture.fov_crop_ratio,
        fixed_crop_size=cfg.capture.fixed_crop_size,
        use_dxcam=cfg.capture.use_dxcam,
    )

    def detector_factory():
        return create_yolo_detector(
            weights_path=cfg.model.weights_path,
            img_size=cfg.model.img_size,
            conf_threshold=cfg.model.conf_threshold,
            iou_threshold=cfg.model.iou_threshold,
        )

    input_port = WinInputAdapter()
    sound_port = PygameSoundBank(cfg.autoshot.sounds_dir)
    debug_view = CvDebugWindow()
    image_store = MediaStore()
    shell = WinShellAdapter()
    audio_port = WasapiLoopbackAdapter(cfg.sound_radar)

    mouse_tracker = None
    if sys.platform == "win32":
        try:
            from src.adapters.raw_input_mouse import RawMouseReader

            mouse_tracker = RawMouseReader()
        except Exception as exc:
            print(f"[Mouse] Raw input unavailable: {exc}")

    autoshot = AssistService(
        cfg=cfg,
        grabber=grabber,
        detector_factory=detector_factory,
        input_port=input_port,
        sound_port=sound_port,
        debug_view=debug_view,
        image_store=image_store,
        mouse_tracker=mouse_tracker,
    )

    radar = RadarService(
        cfg=cfg.sound_radar,
        audio_port=audio_port,
        input_port=input_port,
    )

    return TargetAssistAppWindow(
        cfg=cfg,
        config_path="config.yaml",
        save_config=lambda: save_config(cfg, "config.yaml"),
        autoshot=autoshot,
        radar=radar,
        input_port=input_port,
        debug_view=debug_view,
        shell=shell,
        grabber=grabber,
        audio_port=audio_port,
    )


def main():
    app = build_app()
    app.run()


if __name__ == "__main__":
    main()
