import datetime
import os
import time

import cv2
import keyboard
import mouse
import pygame as pg

from Croper import Croper
from Recognizer import Recognizer

pg.mixer.init()

program_start_sound = pg.mixer.Sound(os.path.join("sounds", "program_start.mp3"))
screen_shot_sound = pg.mixer.Sound(os.path.join("sounds", "screen_shot.mp3"))
on_sound = pg.mixer.Sound(os.path.join("sounds", "ON.wav"))
off_sound = pg.mixer.Sound(os.path.join("sounds", "OFF.wav"))
terrorist_sound = pg.mixer.Sound(os.path.join("sounds", "terrorist.mp3"))
counter_terrorists_sound = pg.mixer.Sound(os.path.join("sounds", "counter_terrorist.mp3"))


class Autoshot:
    def __init__(self):
        self.key_press_delay = 0.5
        self.shoot_cooldown = 0.12  # Пауза между кликами (сек), чтобы не спамить
        self.crop_size = 512

        # Небольшое сужение бокса при проверке, чтобы не стрелять в пустой угол рамки
        # (0.10 = отступаем по 10% ширины слева и справа)
        self.hitbox_shrink_x = 0.10
        self.hitbox_shrink_y = 0.04

        self.croper = Croper(crop_size=self.crop_size, use_dxcam=True)
        os.makedirs(self.croper.images_folder, exist_ok=True)

        self.recognizer = Recognizer(img_size=self.crop_size, conf_threshold=0.45)
        # Укажите путь к вашей обученной модели (.pt или .engine для макс. скорости)
        self.recognizer.load_model("runs/cs_detect/exp/weights/best.pt")

        self.auto_check = False
        self.show_predictions = False

        # ВАЖНО: В YOLO классы начинаются с 0 -> 0: CT, 1: T
        self.enemy_class = 0

    def is_crosshair_on_enemy(self, detections) -> bool:
        cx = self.crop_size / 2.0
        cy = self.crop_size / 2.0

        for cls_id, conf, x1, y1, x2, y2 in detections:
            if cls_id != self.enemy_class:
                continue

            w = x2 - x1
            h = y2 - y1

            # Сужаем рамку только для крупных/средних целей;
            # если враг далеко (ширина < 16 px), проверяем полный бокс без сужения
            if w > 16:
                pad_x = w * self.hitbox_shrink_x
                pad_y = h * self.hitbox_shrink_y
            else:
                pad_x = 0.0
                pad_y = 0.0

            if (x1 + pad_x) <= cx <= (x2 - pad_x) and (y1 + pad_y) <= cy <= (y2 - pad_y):
                return True

        return False

    def check_and_shoot(self, can_shoot: bool) -> bool:
        t0 = time.perf_counter()
        frame_bgr = self.croper.crop_screen_bgr()
        detections = self.recognizer.predict(frame_bgr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        need_shoot = self.is_crosshair_on_enemy(detections)

        if self.show_predictions:
            vis = self.recognizer.draw_predictions(frame_bgr, detections, self.enemy_class, latency_ms)
            cv2.imshow("YOLO Debug", vis)
            cv2.waitKey(1)

        if need_shoot and can_shoot:
            mouse.click("left")
            return True

        return False

    def loop(self):
        print("Loop started!")
        program_start_sound.play()

        key_time_last = time.perf_counter()
        shoot_time_last = 0.0

        while True:
            now = time.perf_counter()
            can_press_key = (now - key_time_last) >= self.key_press_delay
            can_shoot = (now - shoot_time_last) >= self.shoot_cooldown

            if keyboard.is_pressed("F1") and can_press_key:
                key_time_last = now
                screen_shot_sound.play()
                cropped_pil = self.croper.crop_screen_pil()
                ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S_%f")[:-3]
                cropped_pil.save(os.path.join(self.croper.images_folder, f"crop_{ts}.png"))

            elif keyboard.is_pressed("F2") and can_press_key:
                key_time_last = now
                self.auto_check = not self.auto_check
                if self.auto_check:
                    print("Auto shot ON")
                    on_sound.play()
                else:
                    print("Auto shot OFF")
                    off_sound.play()

            elif keyboard.is_pressed("F3") and can_press_key:
                key_time_last = now
                if self.enemy_class == 0:
                    print("Enemy - T")
                    self.enemy_class = 1
                    terrorist_sound.play()
                else:
                    print("Enemy - CT")
                    self.enemy_class = 0
                    counter_terrorists_sound.play()

            elif keyboard.is_pressed("F5") and can_press_key:
                key_time_last = now
                self.show_predictions = not self.show_predictions
                if self.show_predictions:
                    print("Show predictions ON")
                    on_sound.play()
                else:
                    print("Show predictions OFF")
                    off_sound.play()
                    cv2.destroyAllWindows()

            if self.auto_check or keyboard.is_pressed("F4"):
                shot_fired = self.check_and_shoot(can_shoot)
                if shot_fired:
                    shoot_time_last = time.perf_counter()
            else:
                # Не грузим CPU вхолостую на 100%, пока автовыстрел выключен
                time.sleep(0.005)


if __name__ == "__main__":
    autoshot = Autoshot()
    autoshot.loop()