# Hybrid Vision-Language Architecture for Vietnamese Administrative Documents

Mã nguồn chính thức cho bài báo: *"A Hybrid Vision-Language Architecture for Information Extraction and Classification in Vietnamese Administrative Documents"* (IJIES).

Dự án này cung cấp một đường ống (pipeline) hoàn chỉnh ứng dụng AI để tự động trích xuất thông tin từ các văn bản hành chính của Đảng. Hệ thống tích hợp các mô hình:
1. **YOLOv8s**: Phát hiện vùng không gian của 4 trường thông tin (Số hiệu, Ngày ban hành, Trích yếu, Người ký).
2. **EasyOCR**: Nhận dạng ký tự quang học (OCR) được tinh chỉnh cho tiếng Việt.
3. **PhoBERT**: Phân loại lĩnh vực văn bản (Classification) dựa trên nội dung tóm tắt.

## Cài đặt Hướng dẫn sử dụng

0. Clone repository này về máy:
   ```bash
   git clone [https://github.com/your-username/HCMUE-Administrative-Doc-IE.git](https://github.com/your-username/HCMUE-Administrative-Doc-IE.git)
   cd HCMUE-Administrative-Doc-IE
   

1. Chuẩn bị dữ liệu
Giải nén tập dữ liệu HCMUE-DocVQA vào thư mục dataset/. Sau đó chạy script để chia tách tập dữ liệu:
Bash
python scripts/1_split_dataset.py

2. Huấn luyện mô hình YOLOv8
Bash
python scripts/3_train_yolo.py

3. Trích xuất thông tin tự động (Inference End-to-End)
Đường ống hoàn chỉnh lấy đầu vào là ảnh văn bản thô và trả về định dạng JSON cấu trúc.
Bash
python scripts/4_end_to_end.py --image_path "đường/dẫn/đến/ảnh.jpg"

Trích dẫn
Nếu bạn sử dụng mã nguồn hoặc tập dữ liệu EDU-DocVQA cho nghiên cứu của mình, vui lòng trích dẫn:
