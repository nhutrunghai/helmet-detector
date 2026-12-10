# -*- coding: utf-8 -*-
"""
MINH HOA TANG CUONG DU LIEU BANG ANH THAT TRONG DU AN.

Chuong trinh doc anh tu:
    dataset/processed/images/train
hoac:
    reports/samples

Mot cua so hien thi dong thoi anh goc va cac anh sau xu ly:
- Lat trai-phai.
- Doi sang va tuong phan.
- Lam mo.
- Dich anh.

Neu tim thay nhan YOLO tuong ung, chuong trinh cung ve bounding box va cap
nhat khung trong cac phep lat/dich de de quan sat.

Chay bang:
    .venv\Scripts\python.exe vidu\05_minh_hoa_lam_sach_tang_cuong.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_IMAGES = PROJECT_ROOT / "dataset" / "processed" / "images" / "train"
TRAIN_LABELS = PROJECT_ROOT / "dataset" / "processed" / "labels" / "train"
REPORT_IMAGES = PROJECT_ROOT / "reports" / "samples"

GRID_W = 1200
GRID_H = 650
CELL_W = 390
CELL_H = 290


@dataclass(frozen=True)
class Box:
    """Bounding box dang pixel: x1, y1, x2, y2."""

    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class ImageSample:
    """Anh that trong du an va bounding box dau tien neu co."""

    path: Path
    box: Box | None


def find_image_paths() -> list[Path]:
    """Tim cac anh mau that dang co trong du an."""
    paths: list[Path] = []
    if TRAIN_IMAGES.is_dir():
        paths.extend(sorted(TRAIN_IMAGES.glob("*.jpg")))
        paths.extend(sorted(TRAIN_IMAGES.glob("*.jpeg")))
        paths.extend(sorted(TRAIN_IMAGES.glob("*.png")))

    if len(paths) < 4 and REPORT_IMAGES.is_dir():
        for path in sorted(REPORT_IMAGES.glob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path not in paths:
                paths.append(path)

    if not paths:
        raise FileNotFoundError(
            "Khong tim thay anh that trong dataset/processed/images/train "
            "hoac reports/samples."
        )
    return paths[:12]


def read_first_yolo_box(image_path: Path, width: int, height: int) -> Box | None:
    """Doc bounding box dau tien tu nhan YOLO neu file nhan ton tai."""
    label_path = TRAIN_LABELS / f"{image_path.stem}.txt"
    if not label_path.is_file():
        return None

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            _, xc, yc, box_w, box_h = map(float, parts)
        except ValueError:
            continue

        x1 = max(0, round((xc - box_w / 2) * width))
        y1 = max(0, round((yc - box_h / 2) * height))
        x2 = min(width - 1, round((xc + box_w / 2) * width))
        y2 = min(height - 1, round((yc + box_h / 2) * height))
        if x2 > x1 and y2 > y1:
            return Box(x1, y1, x2, y2)
    return None


def load_samples() -> list[ImageSample]:
    """Nap anh that va nhan YOLO tu du an."""
    samples: list[ImageSample] = []
    for path in find_image_paths():
        image = cv2.imread(str(path))
        if image is None:
            continue
        height, width = image.shape[:2]
        samples.append(ImageSample(path, read_first_yolo_box(path, width, height)))
    if not samples:
        raise FileNotFoundError("Khong doc duoc anh mau trong du an.")
    return samples


def move_box(box: Box | None, dx: int, dy: int, width: int, height: int) -> Box | None:
    """Dich khung theo anh va gioi han lai neu can."""
    if box is None:
        return None
    x1 = max(0, min(width - 1, box.x1 + dx))
    y1 = max(0, min(height - 1, box.y1 + dy))
    x2 = max(0, min(width - 1, box.x2 + dx))
    y2 = max(0, min(height - 1, box.y2 + dy))
    return Box(x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def flip_box(box: Box | None, width: int) -> Box | None:
    """Lat bounding box cung chieu voi anh."""
    if box is None:
        return None
    return Box(width - box.x2, box.y1, width - box.x1, box.y2)


def draw_box(image: np.ndarray, box: Box | None, color: tuple[int, int, int]) -> None:
    """Ve bounding box neu anh co nhan YOLO."""
    if box is None:
        return
    cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), color, 3)


def transform_images(image: np.ndarray, box: Box | None) -> list[tuple[str, np.ndarray, Box | None]]:
    """Tao cac anh xu ly tu cung mot anh that."""
    height, width = image.shape[:2]

    flipped = cv2.flip(image, 1)
    bright = cv2.convertScaleAbs(image, alpha=1.28, beta=28)
    blurred = cv2.GaussianBlur(image, (17, 17), 0)

    dx, dy = 90, -25
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    translated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderValue=(114, 114, 114),
    )

    return [
        ("Anh goc", image.copy(), box),
        ("Lat trai - phai", flipped, flip_box(box, width)),
        ("Doi sang + tuong phan", bright, box),
        ("Lam mo Gaussian", blurred, box),
        ("Dich anh", translated, move_box(box, dx, dy, width, height)),
    ]


def fit_to_cell(image: np.ndarray) -> np.ndarray:
    """Thu nho anh vao mot o co kich thuoc co dinh, khong lam meo anh."""
    height, width = image.shape[:2]
    scale = min((CELL_W - 20) / width, (CELL_H - 55) / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    canvas = np.full((CELL_H, CELL_W, 3), (31, 41, 55), dtype=np.uint8)
    left = (CELL_W - resized.shape[1]) // 2
    top = 42 + (CELL_H - 42 - resized.shape[0]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def make_grid(image: np.ndarray, box: Box | None) -> np.ndarray:
    """Ghep cac truong hop vao mot anh lon dang luoi 3 cot."""
    cases = transform_images(image, box)
    grid = np.full((GRID_H, GRID_W, 3), (243, 244, 246), dtype=np.uint8)

    for index, (title, transformed, transformed_box) in enumerate(cases):
        draw_box(transformed, transformed_box, (0, 200, 0))
        cell = fit_to_cell(transformed)
        row, column = divmod(index, 3)
        x = column * CELL_W
        y = row * CELL_H
        grid[y : y + CELL_H, x : x + CELL_W] = cell
        cv2.putText(
            grid,
            title,
            (x + 12, y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 25, 35),
            2,
            cv2.LINE_AA,
        )

    return grid


class GridViewer:
    """Hien thi nhieu ket qua xu ly trong cung mot cua so."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Minh hoa tang cuong du lieu bang anh trong du an")
        self.root.configure(bg="#f3f4f6")
        self.samples = load_samples()
        self.index = 0
        self.photo = None

        self.file_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self.counter_var = tk.StringVar()

        tk.Label(
            root,
            text="CAC PHEP TANG CUONG ANH - HIEN THI TRONG CUNG MOT KHUNG",
            font=("Segoe UI", 14, "bold"),
            bg="#f3f4f6",
            fg="#111827",
            pady=10,
        ).pack()

        tk.Label(
            root,
            textvariable=self.file_var,
            font=("Segoe UI", 10, "bold"),
            bg="#f3f4f6",
            fg="#374151",
        ).pack()

        panel = tk.Frame(root, bg="#ffffff", padx=8, pady=8)
        panel.pack(padx=12, pady=6)
        self.image_label = tk.Label(panel, bg="#1f2937")
        self.image_label.pack()

        tk.Label(
            root,
            textvariable=self.info_var,
            font=("Segoe UI", 10),
            justify="left",
            wraplength=1150,
            bg="#f3f4f6",
            fg="#374151",
            pady=6,
        ).pack()

        controls = tk.Frame(root, bg="#f3f4f6", pady=10)
        controls.pack()
        ttk.Button(
            controls,
            text="<< Anh truoc",
            width=16,
            command=self.previous_image,
        ).pack(side="left", padx=6)
        tk.Label(
            controls,
            textvariable=self.counter_var,
            width=12,
            font=("Segoe UI", 10, "bold"),
            bg="#f3f4f6",
            fg="#374151",
        ).pack(side="left", padx=6)
        ttk.Button(
            controls,
            text="Anh tiep >>",
            width=16,
            command=self.next_image,
        ).pack(side="left", padx=6)
        ttk.Button(
            controls,
            text="Dong",
            width=12,
            command=root.destroy,
        ).pack(side="left", padx=6)

        root.bind("<Left>", lambda _event: self.previous_image())
        root.bind("<Right>", lambda _event: self.next_image())
        self.render()

    def previous_image(self) -> None:
        self.index = (self.index - 1) % len(self.samples)
        self.render()

    def next_image(self) -> None:
        self.index = (self.index + 1) % len(self.samples)
        self.render()

    def render(self) -> None:
        sample = self.samples[self.index]
        image = cv2.imread(str(sample.path))
        if image is None:
            return

        grid = make_grid(image, sample.box)
        rgb = cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.image_label.configure(image=self.photo)

        height, width = image.shape[:2]
        box_text = (
            f" | Bounding box mau xanh: {sample.box}"
            if sample.box is not None
            else " | Anh nay khong co file nhan YOLO tuong ung"
        )
        self.file_var.set(f"Anh dang xem: {sample.path.name}")
        self.info_var.set(
            f"Kich thuoc anh goc: {width} x {height} pixel{box_text}\n"
            "Lat anh va dich anh: bounding box di chuyen theo doi tuong. "
            "Doi sang, tuong phan va lam mo: bounding box giu nguyen."
        )
        self.counter_var.set(f"{self.index + 1} / {len(self.samples)}")


def main() -> None:
    root = tk.Tk()
    GridViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
