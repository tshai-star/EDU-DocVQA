import argparse
import os
import cv2
import re
import unicodedata
import torch
import easyocr
import json
from pyvi import ViTokenizer
from Levenshtein import ratio
from ultralytics import YOLO
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Khởi tạo mô hình toàn cục
ocr_reader = easyocr.Reader(['vi'], gpu=torch.cuda.is_available())
phobert_tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
phobert_model = AutoModelForSequenceClassification.from_pretrained("vinai/phobert-base", num_labels=4)
phobert_model.to('cuda' if torch.cuda.is_available() else 'cpu')
phobert_model.eval()

# Cấu hình CSDL giả định cho Hậu xử lý
AUTHORITY_DB = ["Nguyễn Thị Minh Hồng", "Huỳnh Văn Sơn", "Nguyễn Ngọc Trung", "Nguyễn Tiến Công"]
SUFFIX_DB = ["-BC/ĐU", "-CV/ĐU", "-QĐ/ĐU", "-NQ/ĐU", "-KH/ĐU"]
CLASS_NAMES = {0: 'so_hieu', 1: 'ngay_ban_hanh', 2: 'trich_yeu', 3: 'nguoi_ky'}
DOMAIN_MAP = {0: "Cơ cấu - Tổ chức", 1: "Hành chính - Văn phòng", 2: "Kiểm tra - Giám sát", 3: "Tuyên giáo - Dân vận"}

def normalize_unicode(text):
    return unicodedata.normalize('NFC', text)

def fuzzy_match(ocr_text, valid_catalog, threshold):
    best_match, max_sim = ocr_text, 0
    for valid_str in valid_catalog:
        sim = ratio(ocr_text, valid_str)
        if sim > max_sim:
            max_sim = sim
            best_match = valid_str
    return best_match if max_sim >= threshold else ocr_text

def normalize_date(date_text):
    match = re.search(r'(\d{1,2})[^\d]+(\d{1,2})[^\d]+(\d{4})', date_text)
    return f"{match.group(1).zfill(2)}/{match.group(2).zfill(2)}/{match.group(3)}" if match else date_text

def post_process_field(field_name, text):
    text = normalize_unicode(text.strip())
    if field_name == 'so_hieu': return fuzzy_match(text, SUFFIX_DB, 0.6)
    if field_name == 'ngay_ban_hanh': return normalize_date(text)
    if field_name == 'nguoi_ky': return fuzzy_match(text, AUTHORITY_DB, 0.3)
    return text

def process_image(image_path, yolo_path):
    yolo_model = YOLO(yolo_path)
    results = yolo_model.predict(source=image_path, conf=0.25, iou=0.45, imgsz=1024, verbose=False)
    
    extracted = {v: None for v in CLASS_NAMES.values()}
    extracted['loai_van_ban'] = None
    
    img = cv2.imread(image_path)
    
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0].item())
        class_name = CLASS_NAMES.get(cls_id, 'unknown')
        
        # Cắt và nhận dạng chữ (Đã sửa lỗi text_threshold)
        crop_img = img[max(0, y1):y2, max(0, x1):x2]
        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        ocr_result = ocr_reader.readtext(gray, paragraph=True, contrast_ths=0.05, text_threshold=0.6)
        raw_text = " ".join([t for b, t in ocr_result])
        
        if extracted.get(class_name) is None:
            extracted[class_name] = post_process_field(class_name, raw_text)

    # Phân loại văn bản bằng PhoBERT
    if extracted['trich_yeu']:
        inputs = phobert_tokenizer(ViTokenizer.tokenize(extracted['trich_yeu']), return_tensors="pt", max_length=256, truncation=True)
        inputs = {k: v.to(phobert_model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = phobert_model(**inputs)
        pred_idx = outputs.logits.softmax(dim=-1).argmax().item()
        extracted['loai_van_ban'] = DOMAIN_MAP.get(pred_idx, "Unknown")
        
    return extracted

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất thông tin văn bản hành chính (End-to-End)")
    parser.add_argument("--image_path", type=str, required=True, help="Đường dẫn đến file ảnh cần trích xuất")
    parser.add_argument("--yolo_model", type=str, default="runs/yolov8s_train/weights/best.pt", help="Đường dẫn file .pt của YOLO")
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"Lỗi: Không tìm thấy ảnh tại {args.image_path}")
    else:
        print(f"Đang xử lý tài liệu: {args.image_path} ...")
        result = process_image(args.image_path, args.yolo_model)
        
        print("\n=== KẾT QUẢ TRÍCH XUẤT ===")
        print(json.dumps(result, ensure_ascii=False, indent=4))