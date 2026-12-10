# Motorcycle Helmet Detection

Ứng dụng Streamlit phân tích ảnh và video để phát hiện:

- `BikeWithRider`: xe máy có người lái
- `Helmet`: người lái có mũ bảo hiểm
- `NoHelmet`: người lái không đội mũ

Ứng dụng dùng YOLOv8 để phát hiện, OpenCV để đọc và xử lý ảnh/video, ByteTrack để giữ mã theo dõi qua các khung hình, sau đó lưu ảnh bằng chứng và lịch sử vi phạm vào SQLite.

## Chức năng hiện tại

1. **Tổng quan**: kiểm tra trạng thái model và giới thiệu các chức năng chính.
2. **Phân tích video**: tải video, phân tích từng frame, theo dõi đối tượng và lưu vi phạm.
3. **Phân tích ảnh**: tải một ảnh và hiển thị kết quả nhận diện.
4. **Lịch sử ghi nhận**: xem, lọc và xuất các bản ghi đã lưu.

Ứng dụng không còn cảnh báo bằng âm thanh, webcam trực tuyến hoặc trang biểu đồ thống kê.

## Khởi chạy

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

Sau đó mở địa chỉ Streamlit hiển thị trong terminal.

## Cây thư mục chính

```text
app.py                         # Điểm khởi chạy và điều hướng web
src/
  config.py                    # Cấu hình chung và đường dẫn
  core/
    mo_hinh_yolo.py            # Hàm nạp bộ nhận diện khi bắt đầu phân tích
    xu_ly_anh.py               # Quy trình dùng chung cho ảnh và từng frame video
    cat_roi.py                 # Cắt vùng quan tâm phía trên xe
    ghep_dau_voi_xe.py         # Ghép vùng đầu với đúng xe
    ve_ket_qua.py              # Màu sắc, nhãn và kết quả hiển thị
    theo_doi_video.py          # Theo dõi xe qua nhiều frame
    xac_minh_video.py          # Xác minh trạng thái qua nhiều frame
  interface/
    giao_dien.py               # CSS, menu và điều hướng các trang
    translate.py               # Chuyển nhãn và tên cột sang tiếng Việt
    pages/                     # Mỗi file là một category của web
      phan_tich_anh.py
      phan_tich_video.py
      tong_quan.py
      lich_su.py
  storage/
    database.py                # Lưu và đọc SQLite
    luu_vi_pham.py             # Lưu ảnh bằng chứng và bản ghi vi phạm
scripts/
  dataset/                    # Chuẩn bị và kiểm tra dataset
  training/                   # Huấn luyện và đánh giá model
  testing/                    # Kiểm thử tích hợp
tests/                        # Kiểm thử tự động
vidu/                         # Các ví dụ minh họa xử lý ảnh
```

## Kiểm tra dự án

```powershell
.venv\Scripts\python.exe -m compileall -q src app.py tests scripts
.venv\Scripts\python.exe -m pytest -q
```

## Ghi chú

Dataset và các file model lớn không nên đưa lên GitHub. Dự án cần có `models/best.pt` để chạy nhận diện; đường dẫn này đã được cấu hình trong `src/config.py`.

## Chạy bằng Docker

Docker image đã được cấu hình để chạy Streamlit bằng CPU và đã bao gồm model `models/best.pt`.

```powershell
docker pull nhutrunghai/helmet-detector:latest
docker run --rm -p 8501:8501 `
  -v "${PWD}\alerts:/app/alerts" `
  -v "${PWD}\database:/app/database" `
  -v "${PWD}\outputs:/app/outputs" `
  -v "${PWD}\screenshots:/app/screenshots" `
  nhutrunghai/helmet-detector:latest
```

Mở `http://localhost:8501` trong trình duyệt. Có thể dùng Docker Compose thay cho lệnh trên:

```powershell
docker compose up -d
```

Dừng ứng dụng:

```powershell
docker compose down
```
