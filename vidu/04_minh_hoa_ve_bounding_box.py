"""
Minh hoa cach ve bounding box tu 4 toa do [x1, y1, x2, y2].

Chay:
    .venv\Scripts\python.exe vidu\04_minh_hoa_ve_bounding_box.py

Moi buoc se ve them mot phan:
1. Anh va goc toa do (0, 0)
2. Duong x = x1 va y = y1
3. Goc tren ben trai (x1, y1)
4. Duong x = x2 va y = y2
5. Goc duoi ben phai (x2, y2)
6. Hinh chu nhat bounding box
7. Chieu rong, chieu cao va thong tin day du
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_IMAGES = PROJECT_ROOT / "dataset" / "processed" / "images" / "train"
TRAIN_LABELS = PROJECT_ROOT / "dataset" / "processed" / "labels" / "train"
CANVAS_W = 680
CANVAS_H = 560


@dataclass
class DetectionSample:
    image_path: Path
    box: tuple[int, int, int, int]
    class_name: str


def find_sample() -> DetectionSample:
    """Find a real BikeWithRider annotation from the project dataset."""
    for image_path in sorted(TRAIN_IMAGES.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        label_path = TRAIN_LABELS / f"{image_path.stem}.txt"
        if image is None or not label_path.is_file():
            continue

        height, width = image.shape[:2]
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5 or parts[0] != "0":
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
                return DetectionSample(image_path, (x1, y1, x2, y2), "BikeWithRider")

    raise FileNotFoundError(
        "Khong tim thay anh train co nhan BikeWithRider trong dataset/processed."
    )


def get_font(size: int, bold: bool = False):
    candidates = (
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_and_scale(sample: DetectionSample):
    bgr = cv2.imread(str(sample.image_path))
    if bgr is None:
        raise RuntimeError(f"Khong doc duoc anh: {sample.image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    original_w, original_h = image.size

    scale = min((CANVAS_W - 40) / original_w, (CANVAS_H - 40) / original_h)
    display_w = max(1, round(original_w * scale))
    display_h = max(1, round(original_h * scale))
    display_image = image.resize((display_w, display_h), Image.Resampling.LANCZOS)

    offset_x = (CANVAS_W - display_w) // 2
    offset_y = (CANVAS_H - display_h) // 2
    x1, y1, x2, y2 = sample.box
    display_box = (
        round(offset_x + x1 * scale),
        round(offset_y + y1 * scale),
        round(offset_x + x2 * scale),
        round(offset_y + y2 * scale),
    )
    return (
        display_image,
        (offset_x, offset_y),
        scale,
        (original_w, original_h),
        sample.box,
        display_box,
    )


class BoundingBoxViewer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Minh hoa ve bounding box tu toa do")
        self.root.configure(bg="#f3f4f6")
        self.sample = find_sample()
        self.step = 0
        self.photo = None

        self.title_var = tk.StringVar()
        self.step_var = tk.StringVar()
        self.explanation_var = tk.StringVar()
        self.data_var = tk.StringVar()

        tk.Label(
            root,
            text="Ve bounding box tung buoc tu [x1, y1, x2, y2]",
            font=("Segoe UI", 14, "bold"),
            bg="#f3f4f6",
            fg="#111827",
            pady=10,
        ).pack()

        body = tk.Frame(root, bg="#f3f4f6", padx=12)
        body.pack()

        canvas_frame = tk.LabelFrame(
            body,
            text=" Anh va cac duong toa do ",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#111827",
            padx=8,
            pady=8,
        )
        canvas_frame.grid(row=0, column=0, padx=(0, 14), sticky="n")
        self.image_label = tk.Label(canvas_frame, bg="#1f2937")
        self.image_label.pack()

        info_frame = tk.Frame(body, bg="#f3f4f6", width=390)
        info_frame.grid(row=0, column=1, sticky="n")
        self._make_info_box(info_frame, "Buoc hien tai", self.title_var, "#111827")
        self._make_info_box(
            info_frame,
            "Giai thich",
            self.explanation_var,
            "#374151",
            wraplength=370,
        )
        self._make_info_box(
            info_frame,
            "So lieu",
            self.data_var,
            "#1e3a8a",
            font=("Consolas", 9),
            wraplength=370,
        )

        controls = tk.Frame(root, bg="#f3f4f6", pady=10)
        controls.pack()
        self.previous_button = ttk.Button(
            controls,
            text="<< Pre",
            width=13,
            command=self.previous_step,
        )
        self.previous_button.pack(side="left", padx=6)
        tk.Label(
            controls,
            textvariable=self.step_var,
            width=14,
            font=("Segoe UI", 10, "bold"),
            bg="#f3f4f6",
            fg="#374151",
        ).pack(side="left", padx=6)
        self.next_button = ttk.Button(
            controls,
            text="Next >>",
            width=13,
            command=self.next_step,
        )
        self.next_button.pack(side="left", padx=6)

        root.bind("<Left>", lambda _event: self.previous_step())
        root.bind("<Right>", lambda _event: self.next_step())
        self.render()

    def _make_info_box(
        self,
        parent,
        heading,
        variable,
        color,
        font=("Segoe UI", 10),
        wraplength=390,
    ):
        box = tk.LabelFrame(
            parent,
            text=f" {heading} ",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#111827",
            padx=10,
            pady=8,
        )
        box.pack(fill="x", pady=(0, 10))
        tk.Label(
            box,
            textvariable=variable,
            font=font,
            justify="left",
            anchor="w",
            wraplength=wraplength,
            bg="#ffffff",
            fg=color,
        ).pack(fill="x")

    def previous_step(self):
        self.step = max(0, self.step - 1)
        self.render()

    def next_step(self):
        self.step = min(6, self.step + 1)
        self.render()

    def render(self):
        (
            display_image,
            offset,
            scale,
            original_size,
            box,
            display_box,
        ) = load_and_scale(self.sample)
        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (31, 41, 55))
        canvas.paste(display_image, offset)
        draw = ImageDraw.Draw(canvas)

        x1, y1, x2, y2 = box
        dx1, dy1, dx2, dy2 = display_box
        ox, oy = offset
        font = get_font(16)
        small_font = get_font(13)
        bold_font = get_font(17, bold=True)

        if self.step >= 1:
        # Đường dóng từ x1 và y1 dẫn đến góc trên bên trái.
            draw.line((dx1, oy, dx1, dy1), fill=(250, 204, 21), width=3)
            draw.line((ox, dy1, dx1, dy1), fill=(250, 204, 21), width=3)
            draw.text((max(4, dx1 - 45), oy + 8), f"x1={x1}", fill=(250, 204, 21), font=small_font)
            draw.text((ox + 8, max(4, dy1 - 22)), f"y1={y1}", fill=(250, 204, 21), font=small_font)

        if self.step >= 2:
            draw.ellipse((dx1 - 7, dy1 - 7, dx1 + 7, dy1 + 7), fill=(250, 204, 21))
            draw.text((dx1 + 10, dy1 + 4), f"(x1,y1)=({x1},{y1})", fill=(250, 204, 21), font=small_font)

        if self.step >= 3:
            draw.line((dx2, oy, dx2, dy2), fill=(248, 113, 113), width=3)
            draw.line((ox, dy2, dx2, dy2), fill=(248, 113, 113), width=3)
            draw.text((min(CANVAS_W - 90, dx2 + 8), oy + 8), f"x2={x2}", fill=(248, 113, 113), font=small_font)
            draw.text((ox + 8, min(CANVAS_H - 24, dy2 + 5)), f"y2={y2}", fill=(248, 113, 113), font=small_font)

        if self.step >= 4:
            draw.ellipse((dx2 - 7, dy2 - 7, dx2 + 7, dy2 + 7), fill=(248, 113, 113))
            draw.text((dx2 - 145, dy2 + 7), f"(x2,y2)=({x2},{y2})", fill=(248, 113, 113), font=small_font)

        if self.step >= 5:
            draw.rectangle((dx1, dy1, dx2, dy2), outline=(34, 197, 94), width=5)
            draw.text((dx1 + 8, dy1 + 8), "BOUNDING BOX", fill=(34, 197, 94), font=bold_font)

        if self.step >= 6:
            width = x2 - x1
            height = y2 - y1
            middle_y = round((dy1 + dy2) / 2)
            middle_x = round((dx1 + dx2) / 2)
            draw.line((dx1, dy2 + 12, dx2, dy2 + 12), fill=(96, 165, 250), width=3)
            draw.text((middle_x - 55, min(CANVAS_H - 24, dy2 + 18)), f"rong = {width}px", fill=(96, 165, 250), font=small_font)
            draw.line((dx2 + 12, dy1, dx2 + 12, dy2), fill=(167, 139, 250), width=3)
            draw.text((min(CANVAS_W - 105, dx2 + 18), middle_y), f"cao = {height}px", fill=(167, 139, 250), font=small_font)

        self.photo = ImageTk.PhotoImage(canvas)
        self.image_label.configure(image=self.photo)

        width = x2 - x1
        height = y2 - y1
        self.title_var.set(
            [
                "1. Anh goc va goc toa do",
                "2. Ke duong toi x1 va y1",
                "3. Xac dinh goc tren ben trai",
                "4. Ke duong toi x2 va y2",
                "5. Xac dinh goc duoi ben phai",
                "6. Noi 4 canh thanh bounding box",
                "7. Hien thi rong va cao cua box",
            ][self.step]
        )
        self.step_var.set(f"{self.step + 1} / 7")
        self.explanation_var.set(
            [
                "Goc (0,0) cua anh nam o goc tren ben trai. x tang khi di sang phai, y tang khi di xuong.",
                "x1 la bien trai, y1 la bien tren. Hai duong nay giao nhau tai goc tren ben trai cua box.",
                "Diem vang la (x1,y1). Day la goc dau tien cua khung.",
                "x2 la bien phai, y2 la bien duoi. Hai duong nay se tao goc doi dien.",
                "Diem do la (x2,y2), goc duoi ben phai cua khung.",
                "Noi hai diem doi dien bang 4 canh. Khung nay bao quanh doi tuong.",
                "Rong = x2 - x1. Cao = y2 - y1. Day la cach chuong trinh tinh kich thuoc box.",
            ][self.step]
        )
        self.data_var.set(
            f"Anh: {self.sample.image_path.name}\n"
            f"Box pixel: [x1, y1, x2, y2] = {list(box)}\n"
            f"Goc tren trai: ({x1}, {y1})\n"
            f"Goc duoi phai: ({x2}, {y2})\n"
            f"Rong: {width} pixel | Cao: {height} pixel\n"
            f"He so hien thi: {scale:.3f}"
        )
        self.previous_button.configure(state="normal" if self.step > 0 else "disabled")
        self.next_button.configure(state="normal" if self.step < 6 else "disabled")


def main():
    root = tk.Tk()
    BoundingBoxViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
