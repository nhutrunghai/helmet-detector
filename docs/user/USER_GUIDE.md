# Huong dan su dung

## 1. Khoi chay

Mo PowerShell tai thu muc goc cua du an:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py --server.port 8502
```

Mo trinh duyet tai `http://127.0.0.1:8502`.

Neu chua co moi truong ao:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Cac chuc nang

Ung dung gom 5 chuc nang:

1. **Tong quan**: xem so lieu tong hop va tinh trang he thong.
2. **Phan tich anh**: tai mot anh len de nhan dien xe may, nguoi doi mu va nguoi khong doi mu.
3. **Phan tich video**: tai video hoac chon video mau de phan tich theo tung khung hinh.
4. **Lich su ghi nhan**: xem cac su kien vi pham da luu.
5. **Thong ke**: xem bieu do va xuat du lieu CSV.

## 3. Phan tich anh

Chon **Phan tich anh**, tai tep `.jpg`, `.jpeg` hoac `.png`, sau do bam nut phan tich.

Ket qua gom:

- Anh da ve bounding box.
- So luong xe may, nguoi co mu va nguoi khong co mu.
- Do tin cay cua phat hien.
- Nut tai anh ket qua PNG.

## 4. Phan tich video

Chon **Phan tich video**, sau do:

- Chon video mau trong danh sach; hoac
- Tai video tu may tinh.

He thong se xu ly video, theo doi doi tuong va hien thi video co bounding box.

## 5. Lich su va thong ke

Su kien vi pham duoc luu trong SQLite. Tai trang **Lich su ghi nhan**, co the loc theo lop, nguon va xem anh bang chung.

Tai trang **Thong ke**, co the xem bieu do va tai CSV.

## 6. Mo lai thanh dieu huong

Neu thanh ben trai dang bi an, bam nut mui ten o goc tren ben trai cua Streamlit de hien lai.

## 7. Mau sac nhan dien

- Xanh duong: `BikeWithRider`.
- Xanh la: `Helmet`.
- Do: `NoHelmet`.

## 8. Gioi han

Ket qua phu thuoc vao chat luong anh/video, goc quay, kich thuoc dau nguoi va muc do che khuất. He thong phuc vu muc dich hoc tap va demo, khong thay the quy trinh xu phat thuc te.
