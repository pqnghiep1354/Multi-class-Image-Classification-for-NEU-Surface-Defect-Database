# Phân loại lỗi bề mặt thép (bộ dữ liệu NEU surface defect)

Một notebook Colab, `COMPUTER VISION_PHAN LOAI ANH SEM BE MAT THEP.ipynb`, so sánh sáu model Keras huấn luyện sẵn trên
ImageNet cho sáu loại lỗi của bộ NEU. README này chỉ ghi những gì output đã lưu trong notebook cho thấy. Mỗi con số
ghi kèm ô notebook chứa nó (đếm ô từ 0, theo thứ tự trong file).

Bản tiếng Anh: [README.md](README.md).

## Dữ liệu

- Nguồn: NEU surface defect database trên Kaggle (`kaustubhdikshit/neu-surface-defect-database`), tải bằng
  `kagglehub` (ô 5).
- 1.800 ảnh xám, 6 lớp, mỗi lớp 300 ảnh: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches
  (ô 8, 9, 17).
- Chia 70 / 15 / 15, phân tầng theo lớp, `random_state=42`: 1.260 ảnh train, 270 validation, 270 test (ô 18).

## Cách làm

- Tiền xử lý (ô 12): CLAHE (clip limit 2,0, ô 8×8), làm mờ Gaussian 3×3, đổi cỡ về 224×224, chuyển ảnh xám thành 3
  kênh, đưa giá trị điểm ảnh về [0, 1].
- Tăng cường dữ liệu chỉ cho tập train (ô 21): xoay tới 20°, lật ngang và dọc, zoom 0,2.
- Model (ô 23): backbone huấn luyện sẵn được đóng băng, rồi global average pooling, batch norm, Dense 256 (dropout
  0,5), Dense 128 (dropout 0,3) và softmax 6 lớp.
- Huấn luyện (ô 15, 25): Adam, learning rate 1e-4, batch 32, tối đa 50 epoch, dừng sớm theo validation loss
  (patience 10, lấy lại trọng số tốt nhất), giảm một nửa learning rate sau 5 epoch không cải thiện.

## Kết quả trên tập test (270 ảnh)

Lấy từ bảng tổng hợp ở ô 33 (log từng model ở ô 27 ra cùng số).

| Model | Accuracy | Precision | Recall | Số tham số | Thời gian train (s) |
|---|---|---|---|---|---|
| MobileNetV2 | 0.9963 | 0.9963 | 0.9963 | 2,624,710 | 781.73 |
| MobileNet | 0.9926 | 0.9963 | 0.9926 | 3,529,030 | 770.67 |
| ResNet50V2 | 0.9852 | 0.9888 | 0.9852 | 24,131,206 | 742.01 |
| MobileNetV3Small | 0.9185 | 0.9182 | 0.9148 | 1,122,806 | 776.44 |
| EfficientNetB3 | 0.5852 | 0.7826 | 0.1333 | 11,216,821 | 918.18 |
| EfficientNetB0 | 0.2556 | 0.0000 | 0.0000 | 4,416,297 | 827.50 |

Precision và recall là `keras.metrics.Precision()` và `Recall()` tính trên nhãn one-hot (ngưỡng 0,5), không phải
trung bình theo lớp.

## Kết quả nói lên điều gì

- MobileNetV2 tốt nhất ở đây: đúng 269 trên 270 ảnh test (0,9963). Tập test nhỏ, một ảnh bằng khoảng 0,4 điểm phần
  trăm, nên ba model đầu sát nhau.
- Cả hai model EfficientNet đều hỏng. Nguyên nhân có thể, chưa kiểm: EfficientNet của Keras tự chuẩn hoá đầu vào và
  cần giá trị điểm ảnh trong [0, 255], nhưng notebook đưa vào giá trị trong [0, 1].
- Fine-tune model tốt nhất (ô 36) chạy 6 epoch. Validation accuracy giảm từ 0,9778 sau epoch đầu xuống 0,9333 sau
  epoch thứ sáu. Notebook không có kết quả test cho model đã fine-tune.
- Notebook này không có: đo tốc độ suy luận, CNN tự thiết kế, Vision Transformer hay ensemble. Báo cáo theo từng lớp
  được tính ở ô 25 và lưu ra file, nhưng số của chúng không hiện trong notebook.

## Chạy lại

Mở notebook trên Google Colab với runtime GPU và chạy các ô theo thứ tự. Ô 5 tải dữ liệu bằng `kagglehub`; ô 41 và 42
chép kết quả sang Google Drive, không bắt buộc.

## Giấy phép

MIT, xem [LICENSE](LICENSE). Bộ dữ liệu NEU có điều khoản riêng, xem trang Kaggle của nó.
