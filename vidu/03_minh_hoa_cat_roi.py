"""
Minh hoa cat ROI vung dau trong du an.

Chay:
    .venv\Scripts\python.exe vidu\03_minh_hoa_cat_roi.py

Giao dien hien thi:
1. Anh goc, khung xe va vung ROI du kien.
2. Anh ROI sau khi cat, duoc phong to de de quan sat.

ROI khong phai la khung Helmet/NoHelmet da duoc phat hien.
ROI la mot vung anh duoc cat tu phia tren khung xe de quet lai.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageDraw, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_IMAGES = PROJECT_ROOT / "dataset" / "processed" / "images" / "train"
TRAIN_LABELS = PROJECT_ROOT / "dataset" / "processed" / "labels" / "train"
PREVIEW_SIZE = 520


@dataclass
class Sample:
    image_path: Path
    bike_box: tuple[int, int, int, int]
    roi_box: tuple[int, int, int, int]


def yolo_box_to_pixels(
    line: str,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int] | None:
    """Convert one YOLO label to x1,y1,x2,y2 pixel coordinates."""
    parts = line.split()
    if len(parts) != 5:
        return None

    try:
        class_id = int(parts[0])
        x_center, y_center, box_width, box_height = map(float, parts[1:])
    except ValueError:
        return None

    if class_id != 0:
        return None

    x1 = round((x_center - box_width / 2) * image_width)
    y1 = round((y_center - box_height / 2) * image_height)
    x2 = round((x_center + box_width / 2) * image_width)
    y2 = round((y_center + box_height / 2) * image_height)

    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(x1 + 1, min(image_width, x2))
    y2 = max(y1 + 1, min(image_height, y2))
    return x1, y1, x2, y2


def make_roi(
    bike_box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """
    Create a simplified upper-rider ROI.

    The real detector uses configurable margins and ratios. This example keeps
    the idea visible: expand slightly, then keep the upper part of the bike box.
    """
    x1, y1, x2, y2 = bike_box
    bike_width = x2 - x1
    bike_height = y2 - y1

    roi_x1 = max(0, round(x1 - 0.10 * bike_width))
    roi_y1 = max(0, round(y1 - 0.15 * bike_height))
    roi_x2 = min(image_width, round(x2 + 0.10 * bike_width))
    roi_y2 = min(image_height, round(y1 + 0.60 * bike_height))
    return roi_x1, roi_y1, roi_x2, roi_y2


def find_samples() -> list[Sample]:
    samples: list[Sample] = []
    for image_path in sorted(TRAIN_IMAGES.glob("*.jpg")):
        label_path = TRAIN_LABELS / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]

        for line in label_path.read_text(encoding="utf-8").splitlines():
            bike_box = yolo_box_to_pixels(line, width, height)
            if bike_box is None:
                continue
            roi_box = make_roi(bike_box, width, height)
            if roi_box[2] > roi_box[0] and roi_box[3] > roi_box[1]:
                samples.append(Sample(image_path, bike_box, roi_box))
                break

        if len(samples) >= 12:
            break

    if not samples:
        raise FileNotFoundError(
            "Khong tim thay anh train co nhan BikeWithRider trong dataset/processed."
        )
    return samples


def bgr_to_pil(image_bgr):
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def fit_image(image: Image.Image, size: int = PREVIEW_SIZE) -> Image.Image:
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (31, 41, 55))
    left = (size - image.width) // 2
    top = (size - image.height) // 2
    canvas.paste(image, (left, top))
    return canvas


def draw_boxes(image_bgr, bike_box, roi_box):
    annotated = image_bgr.copy()
    bx1, by1, bx2, by2 = bike_box
    rx1, ry1, rx2, ry2 = roi_box
    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 0, 0), 4)
    cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (0, 165, 255), 4)
    cv2.putText(
        annotated,
        "BIKE BOX",
        (bx1, max(28, by1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        "ROI VUNG DAU",
        (rx1, min(annotated.shape[0] - 10, ry1 + 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 165, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


class RoiViewer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Vi du: Cat ROI vung dau")
        self.root.configure(bg="#f3f4f6")
        self.samples = find_samples()
        self.index = 0
        self.left_photo = None
        self.right_photo = None

        self.title_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self.explain_var = tk.StringVar()

        tk.Label(
            root,
            text="Minh hoa 2 buoc: anh goc va ROI sau khi cat",
            font=("Segoe UI", 14, "bold"),
            bg="#f3f4f6",
            fg="#111827",
            pady=12,
        ).pack()

        body = tk.Frame(root, bg="#f3f4f6", padx=12)
        body.pack()

        self.left_label = self._make_panel(
            body,
            "BUOC 1 - CHUA CAT ROI",
            "Anh goc: khung xanh la xe, khung cam la vung se cat",
            0,
        )
        self.right_label = self._make_panel(
            body,
            "BUOC 2 - SAU KHI CAT ROI",
            "Chi con vung phia tren xe, duoc phong to de quet lai",
            1,
        )

        tk.Label(
            root,
            textvariable=self.title_var,
            font=("Segoe UI", 10, "bold"),
            bg="#f3f4f6",
            fg="#111827",
            pady=8,
        ).pack()
        tk.Label(
            root,
            textvariable=self.info_var,
            font=("Consolas", 9),
            justify="left",
            bg="#f3f4f6",
            fg="#374151",
        ).pack()
        tk.Label(
            root,
            textvariable=self.explain_var,
            font=("Segoe UI", 10),
            justify="left",
            wraplength=1050,
            bg="#f3f4f6",
            fg="#374151",
            pady=8,
        ).pack()

        controls = tk.Frame(root, bg="#f3f4f6", pady=10)
        controls.pack()
        self.back_button = ttk.Button(
            controls,
            text="<< Anh truoc",
            command=self.previous_sample,
        )
        self.back_button.pack(side="left", padx=6)
        self.counter_label = tk.Label(
            controls,
            text="",
            width=14,
            font=("Segoe UI", 10, "bold"),
            bg="#f3f4f6",
            fg="#374151",
        )
        self.counter_label.pack(side="left", padx=6)
        self.next_button = ttk.Button(
            controls,
            text="Anh tiep >>",
            command=self.next_sample,
        )
        self.next_button.pack(side="left", padx=6)

        self.root.bind("<Left>", lambda _event: self.previous_sample())
        self.root.bind("<Right>", lambda _event: self.next_sample())
        self.render()

    def _make_panel(self, parent, heading, subtitle, column):
        panel = tk.LabelFrame(
            parent,
            text=f" {heading} ",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#111827",
            padx=8,
            pady=8,
        )
        panel.grid(row=0, column=column, padx=8, sticky="n")
        label = tk.Label(panel, bg="#1f2937")
        label.pack()
        tk.Label(
            panel,
            text=subtitle,
            font=("Segoe UI", 9),
            bg="#ffffff",
            fg="#4b5563",
            pady=8,
        ).pack()
        return label

    def previous_sample(self):
        self.index = (self.index - 1) % len(self.samples)
        self.render()

    def next_sample(self):
        self.index = (self.index + 1) % len(self.samples)
        self.render()

    def render(self):
        sample = self.samples[self.index]
        image_bgr = cv2.imread(str(sample.image_path))
        height, width = image_bgr.shape[:2]
        x1, y1, x2, y2 = sample.roi_box

        original_with_boxes = draw_boxes(
            image_bgr,
            sample.bike_box,
            sample.roi_box,
        )
        roi_bgr = image_bgr[y1:y2, x1:x2]

        self.left_photo = ImageTk.PhotoImage(fit_image(bgr_to_pil(original_with_boxes)))
        self.right_photo = ImageTk.PhotoImage(fit_image(bgr_to_pil(roi_bgr)))
        self.left_label.configure(image=self.left_photo)
        self.right_label.configure(image=self.right_photo)

        self.title_var.set(f"Anh mau: {sample.image_path.name}")
        self.counter_label.configure(
            text=f"{self.index + 1} / {len(self.samples)}"
        )
        self.info_var.set(
            f"Anh goc: {width} x {height} pixel\n"
            f"Khung xe: {sample.bike_box}\n"
            f"Khung ROI tren anh goc: {sample.roi_box}\n"
            f"Kich thuoc ROI: {x2 - x1} x {y2 - y1} pixel"
        )
        self.explain_var.set(
            "ROI khong phai la Helmet/NoHelmet. Day la anh nho duoc cat tu phia tren "
            "khung xe de YOLO quet lai. Khi YOLO phat hien dau trong ROI, chuong trinh "
            "se cong lai toa do bat dau ROI de dua khung dau ve anh goc."
        )


def main():
    root = tk.Tk()
    RoiViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
