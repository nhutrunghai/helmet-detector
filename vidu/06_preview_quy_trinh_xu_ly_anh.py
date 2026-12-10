"""PREVIEW QUY TRINH XU LY ANH TRONG KHI HUAN LUYEN."""

from __future__ import annotations

import math
import random
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
DEMO_IMAGES = Path(r"D:\helmet-test-videos\demo_images")
IMAGE_SIZE = 640
DISPLAY_SIZE = (560, 430)


def tim_anh_mau() -> Path:
    """Lay mot anh that trong thu muc anh mau cua du an."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted(
        path for path in DEMO_IMAGES.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )
    if not images:
        raise FileNotFoundError(f"Khong tim thay anh trong: {DEMO_IMAGES}")
    return images[0]


def doc_anh(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Khong doc duoc anh: {path}")
    return image


def doc_nhan(image_path: Path, width: int, height: int) -> list[list[float]]:
    """Doc nhan YOLO va doi ve toa do pixel x1, y1, x2, y2."""
    label_path = image_path.with_suffix(".txt")
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) != 5:
            continue
        class_id, cx, cy, box_w, box_h = map(float, values)
        x1 = (cx - box_w / 2) * width
        y1 = (cy - box_h / 2) * height
        x2 = (cx + box_w / 2) * width
        y2 = (cy + box_h / 2) * height
        boxes.append([class_id, x1, y1, x2, y2])
    return boxes


def ve_khung(image: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
    result = image.copy()
    for class_id, x1, y1, x2, y2 in boxes:
        cv2.rectangle(
            result,
            (round(x1), round(y1)),
            (round(x2), round(y2)),
            (0, 220, 0),
            2,
        )
        cv2.putText(
            result,
            f"class {int(class_id)}",
            (round(x1), max(20, round(y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return result


def gioi_han_boxes(
    boxes: list[list[float]], width: int, height: int
) -> list[list[float]]:
    return [
        [class_id, max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)]
        for class_id, x1, y1, x2, y2 in boxes
    ]


def resize_anh(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)


def letterbox(image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    new_width = round(width * scale)
    new_height = round(height * scale)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    pad_x = (IMAGE_SIZE - new_width) // 2
    pad_y = (IMAGE_SIZE - new_height) // 2
    output = cv2.copyMakeBorder(
        resized,
        pad_y,
        IMAGE_SIZE - new_height - pad_y,
        pad_x,
        IMAGE_SIZE - new_width - pad_x,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return output, scale, pad_x, pad_y


def bien_doi_boxes(
    boxes: list[list[float]],
    matrix: np.ndarray,
    width: int,
    height: int,
) -> list[list[float]]:
    """Bien doi 4 goc cua moi khung theo ma tran bien doi anh."""
    transformed = []
    for class_id, x1, y1, x2, y2 in boxes:
        points = np.float32([
            [x1, y1, 1],
            [x2, y1, 1],
            [x1, y2, 1],
            [x2, y2, 1],
        ])
        mapped = (matrix @ points.T).T
        xs = mapped[:, 0]
        ys = mapped[:, 1]
        transformed.append([class_id, xs.min(), ys.min(), xs.max(), ys.max()])
    return gioi_han_boxes(transformed, width, height)


def tao_anh_tang_cuong(
    image: np.ndarray, boxes: list[list[float]]
) -> tuple[list[tuple[str, np.ndarray, list[list[float]]]], np.ndarray]:
    """Tao cac bien the trong cung mot khung xem."""
    height, width = image.shape[:2]
    variants = []

    flipped = cv2.flip(image, 1)
    flip_boxes = [
        [class_id, width - x2, y1, width - x1, y2]
        for class_id, x1, y1, x2, y2 in boxes
    ]
    variants.append(("Lat trai-phai", flipped, flip_boxes))

    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 8, 1.0)
    rotated = cv2.warpAffine(image, matrix, (width, height), borderValue=(114, 114, 114))
    variants.append(("Xoay 8 do", rotated, bien_doi_boxes(boxes, matrix, width, height)))

    shift_matrix = np.float32([[1, 0, 45], [0, 1, 25]])
    shifted = cv2.warpAffine(image, shift_matrix, (width, height), borderValue=(114, 114, 114))
    variants.append(("Dich phai va xuong", shifted, bien_doi_boxes(boxes, shift_matrix, width, height)))

    zoom = cv2.resize(image, None, fx=1.15, fy=1.15, interpolation=cv2.INTER_LINEAR)
    crop_y = (zoom.shape[0] - height) // 2
    crop_x = (zoom.shape[1] - width) // 2
    zoomed = zoom[crop_y:crop_y + height, crop_x:crop_x + width]
    zoom_matrix = np.float32([[1.15, 0, width / 2 - 1.15 * width / 2],
                              [0, 1.15, height / 2 - 1.15 * height / 2]])
    variants.append(("Phong to 15%", zoomed, bien_doi_boxes(boxes, zoom_matrix, width, height)))

    bright = cv2.convertScaleAbs(image, alpha=1.2, beta=35)
    variants.append(("Tang sang va tuong phan", bright, boxes))

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.int16) + 35, 0, 255).astype(np.uint8)
    color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    variants.append(("Doi mau", color, boxes))

    blurred = cv2.GaussianBlur(image, (9, 9), 0)
    variants.append(("Lam mo Gaussian", blurred, boxes))

    mosaic = tao_mosaic(image)
    variants.append(("Mosaic 4 anh", mosaic, []))
    return variants, mosaic


def tao_mosaic(image: np.ndarray) -> np.ndarray:
    """Ghep 4 anh mau thanh mot anh Mosaic."""
    height, width = image.shape[:2]
    small = cv2.resize(image, (width // 2, height // 2))
    images = [
        small,
        cv2.flip(small, 1),
        cv2.convertScaleAbs(small, alpha=1.15, beta=20),
        cv2.GaussianBlur(small, (7, 7), 0),
    ]
    return np.vstack((np.hstack((images[0], images[1])), np.hstack((images[2], images[3]))))


def anh_tk(image: np.ndarray, size: tuple[int, int]) -> ImageTk.PhotoImage:
    display = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


class PreviewApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Preview cac buoc xu ly anh")
        self.root.geometry("1180x820")
        self.root.minsize(980, 700)

        self.source_path = tim_anh_mau()
        self.source = doc_anh(self.source_path)
        self.boxes = doc_nhan(self.source_path, self.source.shape[1], self.source.shape[0])
        self.pages = self.tao_cac_trang()
        self.page_index = 0
        self.photo_refs: list[ImageTk.PhotoImage] = []

        self.title_label = ttk.Label(root, font=("Segoe UI", 16, "bold"))
        self.title_label.pack(pady=(12, 2))
        self.info_label = ttk.Label(root, font=("Segoe UI", 10))
        self.info_label.pack()
        self.canvas = tk.Canvas(root, background="#202124", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=14, pady=12)

        buttons = ttk.Frame(root)
        buttons.pack(pady=(0, 14))
        ttk.Button(buttons, text="<< Pre", command=self.previous).pack(side="left", padx=6)
        ttk.Button(buttons, text="Next >>", command=self.next).pack(side="left", padx=6)
        ttk.Button(buttons, text="Dong", command=root.destroy).pack(side="left", padx=6)
        root.bind("<Left>", lambda _event: self.previous())
        root.bind("<Right>", lambda _event: self.next())
        root.bind("<Configure>", self.on_resize)
        self.render()

    def tao_cac_trang(self) -> list[dict]:
        height, width = self.source.shape[:2]
        # Trang dau phai hien thi dung anh goc, khong ve them bounding box.
        original = self.source.copy()
        resized = resize_anh(self.source)
        resized_boxes = [
            [class_id, x1 * IMAGE_SIZE / width, y1 * IMAGE_SIZE / height,
             x2 * IMAGE_SIZE / width, y2 * IMAGE_SIZE / height]
            for class_id, x1, y1, x2, y2 in self.boxes
        ]
        letter, scale, pad_x, pad_y = letterbox(self.source)
        letter_boxes = [
            [class_id, x1 * scale + pad_x, y1 * scale + pad_y,
             x2 * scale + pad_x, y2 * scale + pad_y]
            for class_id, x1, y1, x2, y2 in self.boxes
        ]
        variants, mosaic = tao_anh_tang_cuong(self.source, self.boxes)

        return [
            {
                "title": "Buoc 1 - Anh goc",
                "text": "Anh duoc doc truc tiep tu dataset, chua ve them khung minh hoa.",
                "images": [("Anh goc", original)],
            },
            {
                "title": "Buoc 2 - Resize ve 640 x 640",
                "text": "Anh bi ep ve kich thuoc vuong; co the lam doi ty le anh.",
                "images": [("Sau resize", resized)],
            },
            {
                "title": "Buoc 3 - Letterbox",
                "text": "Anh duoc thu nho giu ty le, sau do them vien de khong lam meo.",
                "images": [("Sau letterbox", letter)],
            },
            {
                "title": "Buoc 4 - Nhom tang cuong anh",
                "text": "Cac bien the duoc tao tam thoi trong bo nho; khung di theo doi tuong khi can.",
                "images": [(name, img) for name, img, _boxes in variants],
            },
            {
                "title": "Buoc 5 - Anh cuoi cung truoc khi vao YOLO",
                "text": "Day la anh sau khi da chuan hoa va co the duoc dua vao model de hoc.",
                "images": [("Anh dau vao cuoi", letter)],
            },
        ]

    def render(self) -> None:
        page = self.pages[self.page_index]
        self.title_label.configure(text=page["title"])
        self.info_label.configure(
            text=f"{page['text']}    Anh mau: {self.source_path.name}    "
                 f"Trang {self.page_index + 1}/{len(self.pages)}"
        )
        self.canvas.delete("all")
        self.photo_refs.clear()
        self.root.update_idletasks()

        images = page["images"]
        columns = 1 if len(images) == 1 else 4
        available_width = max(700, self.canvas.winfo_width() - 30)
        cell_width = available_width // columns
        cell_height = 510 if len(images) == 1 else 245
        for index, (caption, image) in enumerate(images):
            row, column = divmod(index, columns)
            x = 15 + column * cell_width + cell_width // 2
            y = 28 + row * (cell_height + 34)
            photo = anh_tk(image, (min(cell_width - 20, 520), min(cell_height, 430)))
            self.photo_refs.append(photo)
            self.canvas.create_text(x, y - 10, text=caption, fill="white", font=("Segoe UI", 11, "bold"))
            self.canvas.create_image(x, y + 12, image=photo, anchor="n")

    def on_resize(self, _event) -> None:
        if hasattr(self, "pages"):
            self.render()

    def previous(self) -> None:
        self.page_index = (self.page_index - 1) % len(self.pages)
        self.render()

    def next(self) -> None:
        self.page_index = (self.page_index + 1) % len(self.pages)
        self.render()


if __name__ == "__main__":
    random.seed(1)
    app_root = tk.Tk()
    PreviewApp(app_root)
    app_root.mainloop()
