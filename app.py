from src.autoshot import AutoshotController
from src.capture import ScreenCapture
from src.config import load_config
from src.detector import PlayerDetector


def main():
    cfg = load_config("config.yaml")

    capture = ScreenCapture(
        fov_crop_ratio=cfg.capture.fov_crop_ratio,
        fixed_crop_size=cfg.capture.fixed_crop_size,
        use_dxcam=cfg.capture.use_dxcam,
    )

    detector = PlayerDetector(
        weights_path=cfg.model.weights_path,
        img_size=cfg.model.img_size,
        conf_threshold=cfg.model.conf_threshold,
        iou_threshold=cfg.model.iou_threshold,
    )

    controller = AutoshotController(
        capture=capture,
        detector=detector,
        cfg=cfg.autoshot,
        raw_captures_dir=cfg.capture.raw_captures_dir,
    )
    controller.run()


if __name__ == "__main__":
    main()