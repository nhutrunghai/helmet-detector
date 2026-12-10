# SLIDE THUYẾT TRÌNH ĐỀ TÀI

## Slide 1 - Tên đề tài

# HỆ THỐNG PHÁT HIỆN NGƯỜI ĐI XE MÁY KHÔNG ĐỘI MŨ BẢO HIỂM

### Ứng dụng YOLOv8 và xử lý ảnh với OpenCV

**Môn học:** Nhập môn xử lý ảnh  
**Sinh viên:** ........................................  
**Giảng viên:** ........................................

**Hình minh họa:** Ảnh giao thông có xe máy và khung nhận diện.

---

## Slide 2 - Bài toán thực tế

- Việc kiểm tra người đi xe máy có đội mũ bảo hiểm hay không thường cần quan sát nhiều ảnh hoặc video.
- Nếu kiểm tra thủ công, kết quả phụ thuộc vào người quan sát và tốn thời gian.
- Đề tài xây dựng hệ thống tự động:
  - Phát hiện xe máy và người đi xe.
  - Phát hiện vùng đầu.
  - Phân loại có mũ hoặc không mũ.
  - Vẽ kết quả trực tiếp lên ảnh hoặc video.

**Mục tiêu:** hỗ trợ phân tích hình ảnh giao thông bằng máy tính.

---

## Slide 3 - Chức năng của hệ thống

### Đầu vào

- Một ảnh tĩnh.
- Một video đã tải lên.

### Đầu ra

- Khung bao quanh xe máy.
- Khung bao quanh vùng đầu.
- Nhãn `Có mũ` hoặc `Không mũ`.
- Độ tin cậy của dự đoán.
- Video kết quả đã được vẽ khung và nhãn.

**Hình minh họa:** Chia slide thành hai phần `Ảnh đầu vào` và `Kết quả đầu ra`.

---

## Slide 4 - Công nghệ sử dụng

- **Python:** ngôn ngữ lập trình chính.
- **OpenCV:** đọc ảnh/video, xử lý ma trận pixel, cắt ảnh, biến đổi ảnh và vẽ kết quả.
- **YOLOv8:** mô hình học máy dùng để phát hiện đối tượng.
- **Ultralytics:** thư viện cung cấp API huấn luyện và chạy YOLO.
- **ByteTrack:** theo dõi xe qua nhiều frame video.
- **Streamlit:** xây dựng giao diện web.

### Trọng tâm của đề tài

YOLO chịu trách nhiệm dự đoán đối tượng.  
OpenCV và các phép biến đổi ảnh chịu trách nhiệm chuẩn bị, hỗ trợ và hiển thị dữ liệu ảnh.

---

## Slide 5 - Phương pháp học máy

### Bài toán của dự án

Đây là bài toán **phát hiện đối tượng**, không chỉ là phân loại.

Model đồng thời dự đoán:

- Đối tượng thuộc lớp nào.
- Đối tượng nằm ở vị trí nào trong ảnh.
- Độ tin cậy của dự đoán.

### Các lớp sử dụng

1. `BikeWithRider`: xe máy và người đi xe.
2. `NoHelmet`: vùng đầu không đội mũ.
3. `Helmet`: vùng đầu có đội mũ.

---

## Slide 6 - YOLOv8 được sử dụng như thế nào?

- Dự án sử dụng model nền YOLOv8n.
- YOLOv8n đã được học trước trên một bộ dữ liệu ảnh lớn.
- Model được huấn luyện tiếp trên dữ liệu chuyên về mũ bảo hiểm.
- Cách học này gọi là **transfer learning**, tức là tận dụng kiến thức cũ rồi huấn luyện thêm cho bài toán mới.

### Quy trình ngắn

```text
YOLOv8n đã học trước
          |
          v
Đưa dữ liệu xe máy và mũ bảo hiểm vào huấn luyện
          |
          v
Model chuyên biệt cho 3 lớp của dự án
```

---

## Slide 7 - Xử lý ảnh tham gia ở những giai đoạn nào?

Xử lý ảnh tham gia ở **3 giai đoạn**:

```text
[1] Trước khi huấn luyện
    Làm sạch dữ liệu và tạo ảnh tăng cường

             |
             v

[2] Trong khi huấn luyện
    Resize, letterbox và augmentation theo từng batch

             |
             v

[3] Sau khi huấn luyện
    Xử lý ảnh/frame, cắt ROI, ghép vùng đầu và vẽ kết quả
```

Đây là phần trung tâm của đề tài xử lý ảnh.

---

## Slide 8 - Giai đoạn 1: Chuẩn bị dữ liệu

### File chính

```text
scripts/dataset/xu_ly_anh_du_lieu.py
```

### Luồng xử lý

```text
Ảnh gốc + nhãn YOLO
          |
          v
Kiểm tra nhãn
          |
          v
Sửa tọa độ vượt biên
          |
          v
Chia Train / Validation / Test
          |
          v
Tăng cường riêng tập Train
          |
          v
Lưu ảnh và nhãn đã xử lý
```

---

## Slide 9 - Làm sạch nhãn ảnh

Mỗi đối tượng trong ảnh có một bounding box, tức là khung chữ nhật bao quanh đối tượng.

Nhãn YOLO có dạng:

```text
class_id  center_x  center_y  width  height
```

Chương trình kiểm tra:

- Dòng nhãn có đủ 5 giá trị hay không.
- Mã lớp có hợp lệ hay không.
- Tọa độ có nằm trong ảnh hay không.
- Khung có chiều rộng và chiều cao hợp lệ hay không.

Nếu khung vượt ra ngoài biên ảnh, tọa độ được giới hạn lại. Nếu nhãn sai hoặc khung có diện tích bằng 0, nhãn bị loại bỏ.

### Ý nghĩa xử lý ảnh

Ảnh và nhãn phải khớp nhau. Nếu nhãn sai vị trí, model sẽ học sai đối tượng.

---

## Slide 10 - Tăng cường dữ liệu

Tăng cường dữ liệu là tạo ra các phiên bản khác nhau từ ảnh gốc để model học được nhiều tình huống hơn.

Các phép biến đổi sử dụng:

- **Lật trái-phải:** mô phỏng xe chạy theo hướng ngược lại.
- **Đổi sáng/tương phản:** mô phỏng điều kiện ánh sáng khác nhau.
- **Xoay nhẹ:** mô phỏng camera bị nghiêng.
- **Làm mờ:** mô phỏng ảnh rung hoặc chất lượng thấp.
- **Dịch ảnh:** mô phỏng đối tượng thay đổi vị trí.

```text
Ảnh gốc + nhãn
       |
       v
Biến đổi ảnh
       |
       v
Tính lại bounding box nếu vị trí thay đổi
       |
       v
Lưu ảnh tăng cường và nhãn mới
```

---

## Slide 11 - Vì sao phải cập nhật bounding box?

Bounding box phải di chuyển cùng đối tượng.

### Ví dụ

```text
Ảnh trước khi lật        Ảnh sau khi lật
+-------------+          +-------------+
| Xe      [ ] |    ->    | [ ]      Xe |
+-------------+          +-------------+
```

Nếu chỉ lật ảnh nhưng giữ nguyên tọa độ cũ, khung sẽ nằm sai vị trí.

- Đổi sáng hoặc làm mờ: tọa độ không đổi.
- Lật, xoay hoặc dịch: phải tính lại tọa độ.

Đây là điểm quan trọng của xử lý ảnh trong bài toán phát hiện đối tượng.

---

## Slide 12 - Giai đoạn 2: Xử lý ảnh trong lúc huấn luyện

### File chính

```text
scripts/training/xu_ly_anh_huan_luyen.py
scripts/training/train.py
```

### Luồng xử lý

```text
Ảnh Train
    |
    v
Ultralytics lấy một batch
    |
    v
Đọc ảnh thành ma trận pixel
    |
    v
Resize về kích thước mục tiêu
    |
    v
Letterbox để giữ tỷ lệ ảnh
    |
    v
Lật, xoay, đổi sáng, đổi màu
    |
    v
Mosaic có thể ghép 4 ảnh
    |
    v
Đưa vào YOLO để học
```

**Lưu ý:** Ảnh được đọc thành ma trận pixel trước khi các phép resize,
letterbox và augmentation được thực hiện. Các bước này diễn ra trong
lúc huấn luyện, không phải chỉ sau khi model đã huấn luyện xong.

---

## Slide 13 - Resize và Letterbox

### Resize

Model cần ảnh đầu vào có kích thước thống nhất. Dự án sử dụng kích thước mục tiêu `640 x 640`.

### Letterbox

Không kéo méo ảnh hình chữ nhật thành hình vuông. Thay vào đó:

```text
Ảnh hình chữ nhật
        |
        v
Thu nhỏ nhưng giữ nguyên tỷ lệ
        |
        v
Thêm viền trống
        |
        v
Ảnh vuông 640 x 640
```

Letterbox giúp giữ hình dạng thực tế của xe và người.

Các thao tác này được Ultralytics thực hiện trong lúc tạo dữ liệu đầu vào cho model.

---

## Slide 14 - Augmentation trong lúc huấn luyện

Trong lúc train, Ultralytics có thể tạo biến thể ảnh tạm thời trong bộ nhớ:

- Xoay ảnh.
- Dịch ảnh.
- Phóng to hoặc thu nhỏ.
- Lật ảnh.
- Thay đổi màu, độ sáng và độ bão hòa.
- Ghép Mosaic từ 4 ảnh.

### Khác với giai đoạn 1

```text
Giai đoạn 1:
Tạo ảnh mới và lưu thành file.

Giai đoạn 2:
Tạo biến thể tạm thời trong lúc train,
không nhất thiết lưu thành file.
```

Các tham số được khai báo trong `xu_ly_anh_huan_luyen.py`, còn Ultralytics thực hiện phép biến đổi thực tế.

---

## Slide 15 - Giai đoạn 3: Phân tích ảnh

### File chính

```text
src/core/xu_ly_anh.py
src/core/cat_roi.py
src/core/ghep_dau_voi_xe.py
src/core/ve_ket_qua.py
```

### Luồng xử lý

```text
Người dùng tải ảnh
        |
        v
Đọc ảnh thành ma trận pixel
        |
        v
Model YOLO dự đoán
        |
        v
Lọc kết quả theo confidence
        |
        v
Cắt ROI vùng đầu nếu cần
        |
        v
Ghép vùng đầu với đúng xe
        |
        v
Vẽ khung và nhãn
        |
        v
Hiển thị ảnh kết quả
```

---

## Slide 16 - Ma trận pixel và không gian màu

- Ảnh khi đọc bằng OpenCV được biểu diễn dưới dạng ma trận pixel.
- Mỗi pixel chứa giá trị màu.
- OpenCV thường đọc ảnh màu theo thứ tự `BGR`.
- Khi hiển thị bằng một số thư viện khác, có thể cần đổi sang `RGB`.

Trong dự án:

- OpenCV đọc và xử lý ảnh.
- Ảnh được đổi màu khi cần hiển thị hoặc chuyển qua PIL.
- Model nhận ảnh sau khi thư viện chuẩn bị dữ liệu đầu vào.

### Ý nghĩa

Các phép xử lý như đổi sáng, làm mờ, crop và vẽ khung đều tác động lên ma trận pixel.

---

## Slide 17 - ROI: vùng quan tâm

ROI là viết tắt của **Region of Interest**, nghĩa là vùng quan tâm.

Sau khi model phát hiện xe:

```text
Khung xe
   |
   v
Lấy vùng phía trên khung xe
   |
   v
Phóng vùng này để quét lại vùng đầu
   |
   v
Đưa kết quả Helmet / NoHelmet về tọa độ ảnh gốc
```

### Tác dụng

- Tập trung xử lý vào vùng có khả năng chứa đầu.
- Giúp phát hiện vùng đầu nhỏ rõ hơn.
- Giảm ảnh hưởng của những vùng không liên quan.

ROI không phải là một nhãn mới. ROI là một vùng ảnh được cắt ra để xử lý bổ sung.

---

## Slide 18 - Ghép vùng đầu với xe

Model có thể dự đoán riêng:

- Một khung xe.
- Một khung `Helmet` hoặc `NoHelmet`.

Chương trình kiểm tra quan hệ vị trí:

- Tâm vùng đầu có nằm ngang trong khung xe không?
- Vùng đầu có nằm ở phần trên của khung xe không?
- Hai khung có giao nhau đủ nhiều không?

Nếu phù hợp, vùng đầu được gắn với xe tương ứng.

```text
Xe A + Helmet A      -> Xe A: Có mũ
Xe B + NoHelmet B    -> Xe B: Vi phạm
Xe C không thấy đầu  -> Xe C: Chưa xác minh
```

Đây là xử lý hình học trên tọa độ bounding box.

---

## Slide 19 - Phân tích video

Video được xử lý bằng cách đọc lần lượt từng frame.

```text
Video
  |
  v
Frame 1 -> xử lý như ảnh
Frame 2 -> xử lý như ảnh
Frame 3 -> xử lý như ảnh
   ...
Frame cuối
```

Video có thêm hai thành phần:

- **ByteTrack:** giữ mã theo dõi cho cùng một xe qua nhiều frame.
- **Xác minh theo thời gian:** tổng hợp kết quả nhiều frame để giảm nhận diện sai do một frame bị mờ.

Phần xử lý ảnh trong mỗi frame vẫn dùng chung quy trình của ảnh tĩnh.

---

## Slide 20 - Những kỹ thuật xử lý ảnh của môn học được áp dụng

| Kỹ thuật trong môn học | Cách áp dụng trong dự án |
|---|---|
| Đọc ảnh bằng OpenCV | Đọc ảnh tải lên và đọc từng frame video |
| Ma trận pixel | Ảnh được biểu diễn và xử lý dưới dạng mảng pixel |
| Không gian màu | Chuyển đổi BGR và RGB khi xử lý/hiển thị |
| Resize | Đưa ảnh về kích thước đầu vào của model |
| Letterbox | Thêm viền để giữ tỷ lệ ảnh, tránh méo |
| Biến đổi hình học | Lật, xoay, dịch, phóng to/thu nhỏ |
| Biến đổi cường độ sáng | Đổi sáng và tương phản |
| Lọc ảnh | Làm mờ Gaussian trong tăng cường dữ liệu |
| Crop/ROI | Cắt vùng phía trên xe để quét lại vùng đầu |
| Vẽ ảnh | Vẽ bounding box, nhãn và đường nối |

---

## Slide 21 - Những kỹ thuật chưa sử dụng trực tiếp

Một số kỹ thuật có trong nội dung môn học nhưng chưa phải thành phần chính của dự án:

- Histogram và cân bằng histogram.
- Threshold/Otsu để phân ngưỡng ảnh.
- Canny để phát hiện biên.
- Contour để tìm đường bao.
- Phép hình thái học như erosion và dilation.
- Nhận dạng hình dạng bằng contour.

Không nên nói dự án đã sử dụng các kỹ thuật này nếu code hiện tại chưa thực hiện chúng.

Có thể đề xuất đây là hướng phát triển trong tương lai, ví dụ:

- Dùng histogram để phân tích điều kiện sáng.
- Dùng Canny hoặc contour để minh họa biên đối tượng.
- Dùng morphology để làm sạch ảnh nhị phân trước khi tìm vùng đối tượng.

---

## Slide 22 - Kết quả và giới hạn

### Kết quả

- Có thể phân tích ảnh tĩnh.
- Có thể phân tích video tải lên.
- Hiển thị khung xe và vùng đầu.
- Phân biệt có mũ và không mũ.
- Video có theo dõi đối tượng qua nhiều frame.

### Giới hạn

- Kết quả phụ thuộc vào chất lượng và góc chụp của ảnh.
- Vùng đầu quá nhỏ hoặc bị che có thể làm giảm độ chính xác.
- Ánh sáng yếu, ảnh mờ hoặc nhiều người chen lẫn có thể gây nhầm.
- Dữ liệu huấn luyện cần đa dạng hơn để model tổng quát tốt hơn.

---

## Slide 23 - Kết luận

- Đề tài kết hợp giữa học máy và xử lý ảnh.
- YOLOv8 chịu trách nhiệm phát hiện và phân loại đối tượng.
- Xử lý ảnh tham gia ở cả trước, trong và sau quá trình huấn luyện.
- Các kỹ thuật nổi bật được áp dụng là:
  - Đọc ảnh và ma trận pixel.
  - Chuyển đổi không gian màu.
  - Resize và letterbox.
  - Biến đổi hình học.
  - Đổi sáng, làm mờ.
  - Crop/ROI.
  - Xử lý tọa độ và vẽ kết quả.
- Video sử dụng lại quy trình xử lý ảnh cho từng frame, sau đó bổ sung theo dõi và xác minh theo thời gian.

### Thông điệp cuối

> Xử lý ảnh giúp chuẩn bị dữ liệu tốt hơn, hỗ trợ model học hiệu quả hơn và biến kết quả dự đoán thành thông tin trực quan cho người dùng.

---

## Slide 24 - Cảm ơn

# CẢM ƠN THẦY/CÔ VÀ CÁC BẠN ĐÃ LẮNG NGHE

### Sẵn sàng nhận câu hỏi
