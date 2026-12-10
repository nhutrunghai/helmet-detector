"""
Vi du 2: Giao dien xem tung buoc xu ly anh (<< Back | Next >>)
Minh hoa chi tiet cac buoc tien xu ly & tang cuong du lieu truoc khi dua vao YOLO:
  Buoc 1: Doc anh bang OpenCV (he mau BGR, gia tri 0..255)
  Buoc 2: Doi thu tu mau BGR -> RGB
  Buoc 3: Dua gia tri mau ve khoang 0.0 -> 1.0 (Chuan hoa)
  Buoc 4: Dua anh ve 640x640 giu nguyen ti le + them vien xam (Letterbox)
  Buoc 5: Tang cuong du lieu - Lat anh trai-phai (Horizontal Flip)
  Buoc 6: Tang cuong du lieu - Doi do sang va tuong phan
  Buoc 7: Tang cuong du lieu - Phong to / Thu nho (Scale)
  Buoc 8: Tang cuong du lieu - Ghep 4 anh thanh 1 (Mosaic 4-in-1)

Chay bang lenh:
    .venv\Scripts\python.exe vidu\02_xem_tung_buoc_xu_ly_anh.py
"""

from pathlib import Path
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREVIEW_W = 540
PREVIEW_H = 540


def load_sample_paths() -> list[Path]:
    preferred = [
        PROJECT_ROOT / "dataset" / "processed" / "images" / "train" / "Image_00001.jpg",
        PROJECT_ROOT / "dataset" / "processed" / "images" / "train" / "Image_00002.jpg",
        PROJECT_ROOT / "dataset" / "processed" / "images" / "train" / "Image_00004.jpg",
        PROJECT_ROOT / "dataset" / "processed" / "images" / "train" / "Image_00005.jpg",
    ]
    paths = [p for p in preferred if p.is_file()]
    if len(paths) < 4:
        fallback_dir = PROJECT_ROOT / "reports" / "samples"
        if fallback_dir.is_dir():
            for p in sorted(fallback_dir.glob("*.jpg")):
                if p not in paths:
                    paths.append(p)
                if len(paths) == 4:
                    break
    if not paths:
        raise FileNotFoundError("Khong tim thay anh mau trong thu muc du an.")
    while len(paths) < 4:
        paths.append(paths[0])
    return paths


def letterbox_rgb(image_rgb: np.ndarray, size: int = 640) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), (114, 114, 114), dtype=np.uint8)
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def build_steps() -> list[dict]:
    paths = load_sample_paths()
    bgr_orig = cv2.imread(str(paths[0]))
    h0, w0 = bgr_orig.shape[:2]
    cy, cx = h0 // 2, w0 // 2
    px_bgr = bgr_orig[cy, cx].tolist()

    # Buoc 2: BGR -> RGB
    rgb_orig = cv2.cvtColor(bgr_orig, cv2.COLOR_BGR2RGB)
    px_rgb = rgb_orig[cy, cx].tolist()

    # Buoc 3: Chuan hoa 0..255 -> 0.0..1.0
    rgb_norm = rgb_orig.astype(np.float32) / 255.0
    px_norm = [round(float(v), 3) for v in rgb_norm[cy, cx]]
    # Man hinh chi hien thi duoc so nguyen 0..255, nen ta quy doi lai de xem hinh
    # con ben phai in ro bang so 0.0..1.0 thuc te trong bo nho.
    norm_preview = (rgb_norm * 255.0).astype(np.uint8)

    # Buoc 4: Letterbox 640x640
    img_640 = letterbox_rgb(rgb_orig, 640)

    # Buoc 5: Lat ngang trai-phai
    img_flip = cv2.flip(img_640, 1)

    # Buoc 6: Tang do sang & tuong phan
    img_bright = cv2.convertScaleAbs(img_640, alpha=1.28, beta=28)

    # Buoc 7: Phong to (Zoom 1.45x vao vung trung tam)
    zoom_scale = 1.45
    zw, zh = round(640 * zoom_scale), round(640 * zoom_scale)
    zoomed = cv2.resize(img_640, (zw, zh), interpolation=cv2.INTER_LINEAR)
    start_x = (zw - 640) // 2
    start_y = (zh - 640) // 2
    img_zoom = zoomed[start_y : start_y + 640, start_x : start_x + 640]

    # Buoc 8: Ghep 4 anh thanh 1 (Mosaic 640x640)
    tiles = []
    for p in paths[:4]:
        tile_bgr = cv2.imread(str(p))
        tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
        tiles.append(letterbox_rgb(tile_rgb, 320))
    top_row = np.hstack([tiles[0], tiles[1]])
    bot_row = np.hstack([tiles[2], tiles[3]])
    img_mosaic = np.vstack([top_row, bot_row])
    cv2.line(img_mosaic, (320, 0), (320, 639), (255, 255, 255), 2)
    cv2.line(img_mosaic, (0, 320), (639, 320), (255, 255, 255), 2)

    return [
        {
            "title": "Buoc 1/8: Anh goc OpenCV doc vao (He mau BGR, 0..255)",
            "image": bgr_orig,
            "explain": (
                "Khi OpenCV doc anh tu o cung, moi diem anh (pixel) la 3 con so tu 0 den 255.\n"
                "Tuy nhien OpenCV xep thu tu mau la BGR (Lam - Luc - Do), nguoc voi RGB thong thuong.\n"
                "Neu dem thang mang BGR nay hien len man hinh, mau Do va Xanh duong bi trao cho nhau "
                "(nguoi va xe bi am xanh)."
            ),
            "stats": (
                f"File: {paths[0].name}\n"
                f"Kich thuoc mang (Cao, Rong, Kenh): {bgr_orig.shape}\n"
                f"Kieu du lieu: {bgr_orig.dtype} (so nguyen 0 -> 255)\n"
                f"Gia tri 1 pixel tai tam ({cx}, {cy}): [B, G, R] = {px_bgr}"
            ),
            "code": "img_bgr = cv2.imread('Image_00001.jpg')",
        },
        {
            "title": "Buoc 2/8: Doi thu tu mau BGR -> RGB",
            "image": rgb_orig,
            "explain": (
                "De tra lai dung mau sac that truoc khi dua vao mang hoc may YOLO hoac hien thi web, "
                "ta dao kenh so 0 (Blue) va kenh so 2 (Red) cho nhau.\n"
                "Luc nay moi diem anh mang dung thu tu [Do, Luc, Lam]."
            ),
            "stats": (
                f"Kich thuoc mang: {rgb_orig.shape}\n"
                f"Kieu du lieu: {rgb_orig.dtype} (so nguyen 0 -> 255)\n"
                f"Cung pixel ({cx}, {cy}):\n"
                f"  Truoc (BGR): {px_bgr}  ->  Sau (RGB): {px_rgb}"
            ),
            "code": "img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)",
        },
        {
            "title": "Buoc 3/8: Dua gia tri mau ve khoang 0.0 -> 1.0 (Chuan hoa)",
            "image": norm_preview,
            "explain": (
                "Mang no-ron tinh toan bang phep nhan trong so rat nhay voi so lon. "
                "De viec hoc on dinh va hoi tu nhanh, ta chia toan bo diem anh cho 255.0.\n"
                "Nhin bang mat thuong thi anh khong doi (vi man hinh van hien muc sang tuong duong), "
                "nhung con so trong bo nho da thu gon tu [0..255] ve [0.0..1.0]."
            ),
            "stats": (
                f"Kich thuoc mang: {rgb_norm.shape}\n"
                f"Kieu du lieu: {rgb_norm.dtype} (so thuc 0.0 -> 1.0)\n"
                f"Min = {rgb_norm.min():.3f}, Max = {rgb_norm.max():.3f}\n"
                f"Pixel ({cx}, {cy}): {px_rgb} / 255.0 = {px_norm}"
            ),
            "code": "img_norm = img_rgb.astype(np.float32) / 255.0",
        },
        {
            "title": "Buoc 4/8: Dua ve 640 x 640 giu ti le + them vien xam (Letterbox)",
            "image": img_640,
            "explain": (
                "YOLO yeu cau tat ca anh dau vao cung kich thuoc vuong 640 x 640.\n"
                "Thay vi ep meo anh, thuat toan thu nho giu nguyen ti le goc roi dien them vien xam "
                "(114, 114, 114) vao phan con thieu."
            ),
            "stats": (
                f"Tu anh goc ({w0} x {h0}) -> khung chuan {img_640.shape[1]} x {img_640.shape[0]}\n"
                f"Phan anh that dat o giua, vien xam o tren/duoi.\n"
                f"Hinh dang xe may va mu bao hiem duoc giu nguyen ven."
            ),
            "code": (
                "scale = min(640 / w, 640 / h)\n"
                "resized = cv2.resize(img_rgb, (round(w * scale), round(h * scale)))\n"
                "# dat vao giua nen xam (114, 114, 114) kich thuoc 640x640"
            ),
        },
        {
            "title": "Buoc 5/8: Tang cuong du lieu - Lat ngang trai-phai (Flip)",
            "image": img_flip,
            "explain": (
                "Phep bien doi hinh hoc: soi guong buc anh theo truc doc.\n"
                "Tac dung: Tu 1 tam anh xe chay tu trai sang phai, may co them tinh huong xe chay tu "
                "phai sang trai ma khong can di chup lai ngoai duong.\n"
                "Toa do nhan trong file .txt cung tu dong lat theo: xc_moi = 1.0 - xc_cu."
            ),
            "stats": (
                f"Kich thuoc: {img_flip.shape[1]} x {img_flip.shape[0]}\n"
                f"Bien doi: Doi xung qua truc dung o giua (x = 320)."
            ),
            "code": "img_flip = cv2.flip(img_640, 1)",
        },
        {
            "title": "Buoc 6/8: Tang cuong du lieu - Doi do sang va do tuong phan",
            "image": img_bright,
            "explain": (
                "Phep bien doi mau sac: nhan gia tri pixel voi he so tuong phan (alpha = 1.28) "
                "va cong them do sang (beta = 28).\n"
                "Tac dung: Mo phong troi nang gat hoac troi ram/toi (khi alpha < 1, beta < 0) "
                "de mo hinh khong bi 'hoc vet' theo anh sang cua rieng 1 buoi chup."
            ),
            "stats": (
                f"Kich thuoc: {img_bright.shape[1]} x {img_bright.shape[0]}\n"
                f"Cong thuc: pixel_moi = alpha * pixel_cu + beta\n"
                f"Toa do bounding box giu nguyen khong doi."
            ),
            "code": "img_bright = cv2.convertScaleAbs(img_640, alpha=1.28, beta=28)",
        },
        {
            "title": "Buoc 7/8: Tang cuong du lieu - Phong to / Thu nho (Scale)",
            "image": img_zoom,
            "explain": (
                "Phep bien doi hinh hoc: phong to (nhu hinh dang xem, x1.45) hoac thu nho anh.\n"
                "Tac dung: Luyen cho mo hinh nhan ra duoc ca xe o sat camera (to) lan xe chay o "
                "xa camera (nho xiu)."
            ),
            "stats": (
                f"Phong to 1.45x -> cat lay vung 640 x 640 o giua.\n"
                f"Chiec mu bao hiem va nguoi lai lon hon ro ret trong khung hinh."
            ),
            "code": (
                "zoomed = cv2.resize(img_640, (round(640 * 1.45), round(640 * 1.45)))\n"
                "img_zoom = zoomed[start_y:start_y + 640, start_x:start_x + 640]"
            ),
        },
        {
            "title": "Buoc 8/8: Tang cuong du lieu - Ghep 4 anh thanh 1 (Mosaic)",
            "image": img_mosaic,
            "explain": (
                "Dac san cua YOLO trong luc huan luyen: lay ngau nhien 4 buc anh khac nhau trong "
                "tap train, thu nho ve 320x320 roi ghep vao 4 goc cua khung 640x640.\n"
                "Tac dung: Trong 1 lan nhin, mo hinh hoc duoc nhieu boi canh duong pho khac nhau "
                "va ren kha nang tim nhung chiec mu nho o goc khuat."
            ),
            "stats": (
                f"4 anh nguon: {', '.join(p.name for p in paths[:4])}\n"
                f"Moi anh goc -> 320 x 320, ghep thanh 1 khung 640 x 640."
            ),
            "code": (
                "top_row = np.hstack([anh1_320, anh2_320])\n"
                "bot_row = np.hstack([anh3_320, anh4_320])\n"
                "img_mosaic = np.vstack([top_row, bot_row])"
            ),
        },
    ]


class StepViewerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Vi du 2: Xem tung buoc xu ly anh (<< Back | Next >>)")
        self.root.configure(bg="#f5f6f8")

        self.steps = build_steps()
        self.index = 0
        self.current_photo = None

        self.title_var = tk.StringVar()
        self.counter_var = tk.StringVar()
        self.explain_var = tk.StringVar()
        self.stats_var = tk.StringVar()
        self.code_var = tk.StringVar()

        tk.Label(
            root,
            textvariable=self.title_var,
            font=("Segoe UI", 13, "bold"),
            bg="#f5f6f8",
            fg="#111827",
            pady=10,
        ).pack()

        body = tk.Frame(root, bg="#f5f6f8", padx=16, pady=4)
        body.pack()

        # Ben trai: khung hien thi anh
        img_panel = tk.Frame(body, bg="#ffffff", bd=1, relief="solid", padx=8, pady=8)
        img_panel.grid(row=0, column=0, padx=(0, 14), sticky="n")
        self.image_label = tk.Label(img_panel, bg="#1f2937")
        self.image_label.pack()

        # Ben phai: giai thich + thong so + code
        info_panel = tk.Frame(body, bg="#f5f6f8", width=440)
        info_panel.grid(row=0, column=1, sticky="ns")

        self._add_card(info_panel, "Giai thich de hieu", self.explain_var, "#1f2937")
        self._add_card(info_panel, "Thong so thuc te tren anh", self.stats_var, "#0f172a")
        self._add_card(
            info_panel,
            "Code xu ly anh tuong ung",
            self.code_var,
            "#1e3a8a",
            font=("Consolas", 9),
        )

        # Thanh dieu huong << Back | Next >>
        nav = tk.Frame(root, bg="#f5f6f8", pady=12)
        nav.pack()

        self.back_btn = ttk.Button(nav, text="<< Back", width=14, command=self.prev_step)
        self.back_btn.pack(side="left", padx=8)

        tk.Label(
            nav,
            textvariable=self.counter_var,
            font=("Segoe UI", 10, "bold"),
            bg="#f5f6f8",
            fg="#374151",
            width=14,
        ).pack(side="left", padx=8)

        self.next_btn = ttk.Button(nav, text="Next >>", width=14, command=self.next_step)
        self.next_btn.pack(side="left", padx=8)

        root.bind("<Left>", lambda _event: self.prev_step())
        root.bind("<Right>", lambda _event: self.next_step())

        self.render()

    def _add_card(self, parent, title, text_var, fg_color, font=("Segoe UI", 10)):
        card = tk.LabelFrame(
            parent,
            text=f" {title} ",
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#111827",
            padx=12,
            pady=8,
        )
        card.pack(fill="x", pady=(0, 10))
        tk.Label(
            card,
            textvariable=text_var,
            font=font,
            bg="#ffffff",
            fg=fg_color,
            justify="left",
            wraplength=420,
            anchor="w",
        ).pack(fill="x")

    def prev_step(self):
        if self.index > 0:
            self.index -= 1
            self.render()

    def next_step(self):
        if self.index < len(self.steps) - 1:
            self.index += 1
            self.render()

    def render(self):
        step = self.steps[self.index]
        self.title_var.set(step["title"])
        self.counter_var.set(f"Buoc {self.index + 1} / {len(self.steps)}")
        self.explain_var.set(step["explain"])
        self.stats_var.set(step["stats"])
        self.code_var.set(step["code"])

        img = step["image"]
        h, w = img.shape[:2]
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        disp_w, disp_h = round(w * scale), round(h * scale)
        pil_img = Image.fromarray(img).resize((disp_w, disp_h), Image.Resampling.LANCZOS)

        # Dat len nen xam co dinh de cua so khong bi nhay kich thuoc khi bam Next
        canvas = Image.new("RGB", (PREVIEW_W, PREVIEW_H), (31, 41, 55))
        canvas.paste(pil_img, ((PREVIEW_W - disp_w) // 2, (PREVIEW_H - disp_h) // 2))
        self.current_photo = ImageTk.PhotoImage(canvas)
        self.image_label.configure(image=self.current_photo)

        self.back_btn.configure(state="normal" if self.index > 0 else "disabled")
        self.next_btn.configure(state="normal" if self.index < len(self.steps) - 1 else "disabled")


def main():
    root = tk.Tk()
    StepViewerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()