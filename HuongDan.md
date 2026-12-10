# HƯỚNG DẪN PHẦN XỬ LÝ ẢNH TRONG DỰ ÁN

## 1. Tổng quan

Dự án phát hiện người đi xe máy có đội mũ bảo hiểm hay không. Phần xử lý ảnh không chỉ xuất hiện ở một chỗ, mà tham gia ở **3 giai đoạn**:

1. **Trước khi huấn luyện model: chuẩn bị dữ liệu**
2. **Trong quá trình huấn luyện model**
3. **Sau khi huấn luyện: phân tích ảnh hoặc từng frame video**

Có thể hình dung toàn bộ quá trình như sau:

```text
Ảnh gốc và nhãn
        |
        v
[1] Làm sạch và tăng cường dữ liệu
        |
        v
[2] Đưa ảnh vào YOLO để huấn luyện
        |
        v
[3] Đưa ảnh/video mới vào model để nhận diện
        |
        v
Kết quả: khung xe, vùng đầu, có mũ/không mũ
```

## 2. Giai đoạn 1: Chuẩn bị dữ liệu

### Sơ đồ luồng

```text
Ảnh gốc + file nhãn YOLO
          |
          v
Kiểm tra và làm sạch nhãn
          |
          v
Chia thành Train / Validation / Test
          |
          v
Chỉ lấy ảnh Train để tăng cường
          |
          v
Lật, đổi sáng, xoay, làm mờ, dịch ảnh
          |
          v
Cập nhật lại tọa độ bounding box
          |
          v
Lưu ảnh và nhãn mới vào dataset/processed
```

### File thực hiện

```text
scripts/dataset/xu_ly_anh_du_lieu.py
```

### Chi tiết xử lý

#### 2.1. Đọc ảnh và nhãn

Mỗi ảnh có một file nhãn tương ứng. File nhãn YOLO có dạng:

```text
class_id center_x center_y width height
```

Các giá trị tọa độ thường được chuẩn hóa về khoảng `0` đến `1`.

Ví dụ:

```text
2 0.52 0.31 0.08 0.12
```

Trong đó:

- `2`: mã lớp Helmet.
- `0.52`: tâm khung nằm tại 52% chiều rộng ảnh.
- `0.31`: tâm khung nằm tại 31% chiều cao ảnh.
- `0.08`: chiều rộng khung bằng 8% chiều rộng ảnh.
- `0.12`: chiều cao khung bằng 12% chiều cao ảnh.

#### 2.2. Làm sạch nhãn

Chương trình kiểm tra:

- File nhãn có đủ 5 giá trị hay không.
- `class_id` có thuộc các lớp của dự án hay không.
- Tọa độ có nằm trong ảnh hay không.
- Khung có chiều rộng và chiều cao lớn hơn 0 hay không.
- Khung có bị vượt ra ngoài biên ảnh hay không.

Nếu khung bị vượt biên, chương trình cắt tọa độ về khoảng hợp lệ. Nếu nhãn sai định dạng hoặc có diện tích bằng 0, nhãn đó bị loại bỏ.

Mục đích là tránh đưa nhãn lỗi vào quá trình huấn luyện.

#### 2.3. Chia dữ liệu

Ảnh được chia thành:

```text
Train       70%: dùng để model học
Validation  20%: dùng để theo dõi model trong lúc học
Test        10%: dùng để đánh giá sau cùng
```

Các tập không được trùng ảnh với nhau. Ảnh tăng cường chỉ được tạo từ tập `Train`, không tạo từ `Validation` hoặc `Test`.

#### 2.4. Tăng cường dữ liệu

Tăng cường dữ liệu là tạo ra phiên bản khác của ảnh gốc để model gặp nhiều tình huống hơn.

Các phép biến đổi được viết trong lớp `AugmentationEngine`:

- **Lật trái-phải**: tạo tình huống xe xuất hiện theo hướng ngược lại.
- **Đổi sáng và tương phản**: mô phỏng ảnh sáng, tối hoặc ánh sáng không đều.
- **Xoay nhẹ**: mô phỏng camera bị nghiêng.
- **Làm mờ**: mô phỏng ảnh rung hoặc chất lượng thấp.
- **Dịch ảnh**: mô phỏng đối tượng nằm lệch vị trí.

#### 2.5. Vì sao phải cập nhật tọa độ?

Nhãn phải đi cùng đối tượng.

Ví dụ, nếu người đi xe nằm bên trái ảnh rồi ảnh được lật sang phải, tọa độ khung cũng phải lật theo. Nếu chỉ biến đổi ảnh mà giữ nguyên nhãn cũ, model sẽ học sai vị trí.

Các phép biến đổi màu như đổi sáng hoặc làm mờ không làm đối tượng đổi vị trí, nên tọa độ giữ nguyên.

Các phép biến đổi hình học như lật, xoay hoặc dịch ảnh phải tính lại tọa độ bounding box.

## 3. Giai đoạn 2: Xử lý ảnh trong lúc huấn luyện

### Sơ đồ luồng

```text
Ảnh Train đã chuẩn bị
          |
          v
Ultralytics lấy một batch ảnh
          |
          v
Resize về kích thước 640 x 640
          |
          v
Letterbox: thêm viền để giữ tỷ lệ ảnh
          |
          v
Lật, xoay, đổi sáng, thay đổi màu
          |
          v
Mosaic: có thể ghép 4 ảnh
          |
          v
Đưa batch ảnh đã biến đổi vào YOLO
          |
          v
Tính loss và cập nhật trọng số
```

### File liên quan

```text
scripts/training/xu_ly_anh_huan_luyen.py
scripts/training/train.py
```

### Chi tiết xử lý

#### 3.1. Vai trò của `xu_ly_anh_huan_luyen.py`

File này tập trung các cấu hình xử lý ảnh dùng trong lúc train:

- Kích thước đầu vào `640 x 640`.
- Góc xoay tối đa.
- Tỷ lệ dịch ảnh.
- Tỷ lệ phóng to hoặc thu nhỏ.
- Xác suất lật ảnh.
- Mức thay đổi màu và độ sáng.
- Xác suất Mosaic.

File không tự viết lại toàn bộ mã nguồn của Ultralytics. Nó tạo ra một cấu hình rồi truyền cấu hình đó cho `model.train(...)`.

#### 3.2. Resize

Model thường nhận ảnh có kích thước thống nhất. Vì vậy ảnh được đưa về kích thước mục tiêu, trong dự án là `640 x 640`.

Resize giúp các ảnh có kích thước ban đầu khác nhau đều có thể đưa vào cùng một batch.

#### 3.3. Letterbox

Nếu ép một ảnh hình chữ nhật thành hình vuông trực tiếp, đối tượng có thể bị kéo méo.

Letterbox giữ nguyên tỷ lệ ảnh, sau đó thêm phần viền trống để đủ kích thước vuông.

Ví dụ:

```text
Ảnh gốc 1280 x 720
        |
        v
Thu nhỏ nhưng vẫn giữ tỷ lệ
        |
        v
Thêm viền trên/dưới hoặc trái/phải
        |
        v
Ảnh đầu vào 640 x 640
```

Letterbox được Ultralytics thực hiện tự động khi ảnh được đưa vào model.

#### 3.4. Augmentation trong lúc train

Khác với giai đoạn 1, các biến đổi trong giai đoạn này thường được tạo ngay trong bộ nhớ theo từng batch. Chúng không nhất thiết được lưu thành file ảnh mới.

Ví dụ, cùng một ảnh gốc có thể được Ultralytics lật hoặc đổi sáng khác nhau ở các lần đưa vào model.

Điều này giúp model không chỉ ghi nhớ một phiên bản cố định của ảnh.

#### 3.5. Mosaic

Mosaic ghép bốn ảnh thành một ảnh lớn hơn:

```text
+-----------+-----------+
|  Ảnh 1    |  Ảnh 2    |
+-----------+-----------+
|  Ảnh 3    |  Ảnh 4    |
+-----------+-----------+
```

Sau đó các tọa độ bounding box của cả bốn ảnh được quy đổi sang vị trí mới.

Mosaic giúp model học nhiều đối tượng có kích thước và vị trí khác nhau trong cùng một ảnh.

#### 3.6. Điểm khác với giai đoạn 1

```text
Giai đoạn 1:
Biến đổi ảnh -> lưu ảnh mới và nhãn mới ra ổ đĩa

Giai đoạn 2:
Biến đổi ảnh -> thường diễn ra tạm thời trong lúc tạo batch
                 -> không nhất thiết lưu thành file
```

Sau khi ảnh đã được chuẩn bị, model nhận batch ảnh, tính kết quả dự đoán, so sánh với nhãn đúng, tính hàm mất mát rồi cập nhật trọng số.

## 4. Giai đoạn 3: Phân tích ảnh và video sau huấn luyện

### Sơ đồ phân tích ảnh

```text
Người dùng tải ảnh
        |
        v
Đọc ảnh và đổi về ma trận BGR
        |
        v
Model YOLO dự đoán
        |
        v
Lấy tọa độ, lớp và confidence
        |
        v
Cắt ROI phía trên xe nếu cần
        |
        v
Ghép vùng đầu với đúng xe
        |
        v
Vẽ bounding box và nhãn
        |
        v
Hiển thị kết quả
```

### Sơ đồ phân tích video

```text
Người dùng tải video
        |
        v
Đọc từng frame
        |
        v
Đưa từng frame vào quy trình xử lý ảnh
        |
        v
Theo dõi xe qua nhiều frame bằng ByteTrack
        |
        v
Xác minh trạng thái qua nhiều frame
        |
        v
Vẽ kết quả lên frame
        |
        v
Ghép các frame thành video kết quả
```

### File chính

```text
src/core/xu_ly_anh.py
src/core/cat_roi.py
src/core/ghep_dau_voi_xe.py
src/core/ve_ket_qua.py
src/core/theo_doi_video.py
src/core/xac_minh_video.py
```

### Chi tiết xử lý

#### 4.1. Đọc ảnh

Ảnh tải lên được kiểm tra định dạng, kích thước và hướng ảnh. Sau đó ảnh được chuyển thành ma trận pixel để OpenCV và model xử lý.

#### 4.2. Model dự đoán

YOLO trả về các thông tin chính:

- Lớp đối tượng: xe máy, có mũ hoặc không mũ.
- Độ tin cậy của dự đoán.
- Tọa độ khung theo dạng `[x1, y1, x2, y2]`.

Trong đó:

- `(x1, y1)` là góc trên bên trái.
- `(x2, y2)` là góc dưới bên phải.

#### 4.3. Cắt ROI

ROI là viết tắt của `Region of Interest`, nghĩa là vùng quan tâm.

Sau khi phát hiện khung xe, chương trình có thể lấy vùng phía trên xe làm ROI để quét lại vùng đầu ở kích thước lớn hơn.

Mục đích là giúp model dễ phát hiện mũ ở những ảnh mà vùng đầu quá nhỏ trong toàn ảnh.

#### 4.4. Ghép đầu với xe

Model có thể phát hiện một khung xe và một khung đầu riêng biệt. Chương trình dùng vị trí hình học để kiểm tra:

- Tâm vùng đầu có nằm ngang trong vùng xe không.
- Vùng đầu có nằm ở phần trên của xe không.
- Hai khung có giao nhau đủ nhiều không.

Nếu phù hợp, vùng đầu được gắn vào đúng xe.

#### 4.5. Phân tích video

Video thực chất được tách thành nhiều frame. Mỗi frame được xử lý bằng quy trình nhận diện ảnh.

Video có thêm hai phần:

- **Theo dõi đối tượng**: ByteTrack cố gắng giữ cùng một mã cho cùng một xe qua các frame.
- **Xác minh theo thời gian**: kết quả có mũ hoặc không mũ được theo dõi qua nhiều frame để giảm kết luận sai do một frame bị mờ hoặc nhận diện nhầm.

## 5. Bảng tóm tắt để thuyết trình

| Giai đoạn | File chính | Xử lý ảnh chính | Kết quả |
|---|---|---|---|
| Trước train | `scripts/dataset/xu_ly_anh_du_lieu.py` | Làm sạch, biến đổi ảnh, cập nhật nhãn | Dataset sẵn sàng |
| Trong train | `scripts/training/xu_ly_anh_huan_luyen.py`, `train.py` | Resize, letterbox, augmentation, Mosaic | Batch ảnh đưa vào YOLO |
| Sau train | `src/core/xu_ly_anh.py` và các module liên quan | Đọc ảnh/frame, ROI, ghép vùng, vẽ kết quả | Kết quả nhận diện |

## 6. Câu kết luận ngắn

Trong dự án, xử lý ảnh đóng vai trò chuẩn bị và biến đổi dữ liệu trước khi học, biến đổi ảnh trong lúc huấn luyện để model học được nhiều tình huống hơn, và xử lý ảnh đầu vào sau huấn luyện để chuẩn bị cho việc nhận diện, cắt ROI, ghép các đối tượng và hiển thị kết quả.

YOLO là phần học máy chịu trách nhiệm dự đoán đối tượng. OpenCV và các phép biến đổi ảnh hỗ trợ YOLO bằng cách chuẩn bị ảnh, thay đổi ảnh phù hợp và xử lý kết quả sau khi dự đoán.
