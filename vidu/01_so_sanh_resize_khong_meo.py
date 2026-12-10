"""
Vi du 1: So sanh giua:
1. Ep thang kich thuoc ve 640x640 (lam anh bi meo ti le)
2. Thu nho giu nguyen ti le + them vien xam (Letterbox 640x640, khong bi meo)

Chay bang lenh:
    .venv\Scripts\python.exe vidu\01_so_sanh_resize_khong_meo.py
"""

from pathlib import Path
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_SIZE = 640
PREVIEW_SIZE = 500


def find_sample_images() -> list[tuple[str, Path]]:
    candidates = [
        (
            "Anh ngang (1513 x 801)",
            PROJECT_ROOT / "dataset" / "processed" / "images" / "train" / "Image_00001.jpg",
        ),
        (
            "Anh doc (355 x 606)",
            PROJECT_ROOT / "dataset" / "processed" / "images" / "train" / "Image_00002.jpg",
        ),
        (
            "Anh mau trong reports (1513 x 801)",
            PROJECT_ROOT / "reports" / "samples" / "train_sample_1_Image_00001.jpg",
        ),
    ]
    found = [(label, path) for label, path in candidates if path.is_file()]
    if not found:
        for folder in (
            PROJECT_ROOT / "dataset" / "processed" / "images" / "train",
            PROJECT_ROOT / "reports" / "samples",
        ):
            if folder.is_dir():
                for img_path in sorted(folder.glob("*.jpg"))[:2]:
                    found.append((img_path.name, img_path))
    if not found:
        raise FileNotFoundError("Khong tim thay anh mau trong thu muc du an.")
    return found


def resize_stretch(image_bgr: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """Cach 1: Ep thang ve hinh vuong -> bi meo hinh neu anh goc khong vuong."""
    return cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_LINEAR)


def resize_letterbox(
    image_bgr: np.ndarray,
    size: int = TARGET_SIZE,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, tuple[int, int], float]:
    """Cach 2: Thu nho giu nguyen ti le + chen vien xam (chuan cua YOLO)."""
    h, w = image_bgr.shape[:2]
    scale = min(size / w, size / h)
    new_w = round(w * scale)
    new_h = round(h * scale)

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad_color, dtype=np.uint8)

    pad_left = (size - new_w) // 2
    pad_top = (size - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas, (new_w, new_h), scale


def bgr_to_tk(image_bgr: np.ndarray, display_size: int = PREVIEW_SIZE) -> ImageTk.PhotoImage:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb).resize((display_size, display_size), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil_img)


class ResizeCompareApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Vi du 1: Ep kich thuoc vs Them vien chong meo (640 x 640)")
        self.root.configure(bg="#f5f6f8")

        self.samples = find_sample_images()
        self.sample_index = 0

        self.header_var = tk.StringVar()
        self.left_info_var = tk.StringVar()
        self.right_info_var = tk.StringVar()

        header = tk.Label(
            root,
            textvariable=self.header_var,
            font=("Segoe UI", 12, "bold"),
            bg="#f5f6f8",
            fg="#111827",
            pady=10,
        )
        header.pack()

        frame = tk.Frame(root, bg="#f5f6f8", padx=16, pady=4)
        frame.pack()

        # Cột trái: ép thẳng nên ảnh bị méo
        left_box = tk.LabelFrame(
            frame,
            text=" Cach 1: Chi chinh kich thuoc (Ep thang 640 x 640) ",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#b91c1c",
            padx=10,
            pady=10,
        )
        left_box.grid(row=0, column=0, padx=10)
        self.left_img_label = tk.Label(left_box, bg="#ffffff")
        self.left_img_label.pack()
        tk.Label(
            left_box,
            textvariable=self.left_info_var,
            font=("Segoe UI", 9),
            bg="#ffffff",
            fg="#374151",
            justify="left",
            wraplength=PREVIEW_SIZE,
            pady=8,
        ).pack()

        # Cột phải: Letterbox, thêm viền xám nên ảnh không bị méo
        right_box = tk.LabelFrame(
            frame,
            text=" Cach 2: Giu ti le + Them vien xam (Letterbox 640 x 640) ",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#15803d",
            padx=10,
            pady=10,
        )
        right_box.grid(row=0, column=1, padx=10)
        self.right_img_label = tk.Label(right_box, bg="#ffffff")
        self.right_img_label.pack()
        tk.Label(
            right_box,
            textvariable=self.right_info_var,
            font=("Segoe UI", 9),
            bg="#ffffff",
            fg="#374151",
            justify="left",
            wraplength=PREVIEW_SIZE,
            pady=8,
        ).pack()

        controls = tk.Frame(root, bg="#f5f6f8", pady=10)
        controls.pack()
        if len(self.samples) > 1:
            ttk.Button(
                controls,
                text="Doi anh mau (Ngang / Doc)",
                command=self.next_sample,
            ).pack(side="left", padx=6)
        ttk.Button(controls, text="Dong", command=root.destroy).pack(side="left", padx=6)

        self.render()

    def next_sample(self):
        self.sample_index = (self.sample_index + 1) % len(self.samples)
        self.render()

    def render(self):
        label, path = self.samples[self.sample_index]
        img = cv2.imread(str(path))
        h, w = img.shape[:2]

        stretched = resize_stretch(img, TARGET_SIZE)
        letterboxed, (new_w, new_h), scale = resize_letterbox(img, TARGET_SIZE)

        self.left_photo = bgr_to_tk(stretched)
        self.right_photo = bgr_to_tk(letterboxed)
        self.left_img_label.configure(image=self.left_photo)
        self.right_img_label.configure(image=self.right_photo)

        self.header_var.set(
            f"Anh goc: {path.name} ({w} x {h} pixel)  ->  Chuan dau vao YOLO: 640 x 640 pixel"
        )
        self.left_info_var.set(
            f"cv2.resize(anh, (640, 640))\n"
            f"Ti le rong/cao goc ({w/h:.2f}) bi ep thanh 1.00.\n"
            f"Hau qua: Xe may va mu bao hiem bi bop meo, sai lech hinh dang that."
        )
        self.right_info_var.set(
            f"Thu nho theo ti le {scale:.3f} -> {new_w} x {new_h}, bu vien xam (114, 114, 114).\n"
            f"Ti le rong/cao van giu nguyen {new_w/new_h:.2f}.\n"
            f"Ket qua: Hinh dang xe va mu giu nguyen, mo hinh hoc dung hinh khoi."
        )


def main():
    root = tk.Tk()
    ResizeCompareApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
