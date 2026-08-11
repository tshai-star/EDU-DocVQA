import os
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

def main():
    yaml_file_path = 'data.yaml'
    if not os.path.exists(yaml_file_path):
        print("Không tìm thấy data.yaml. Hãy chạy 1_split_dataset.py trước.")
        return

    print("Bắt đầu huấn luyện YOLOv8s (100 Epochs)...")
    model = YOLO('yolov8s.pt')
    
    model.train(
        data=yaml_file_path,
        imgsz=1024,
        batch=16,
        epochs=100,
        patience=20,
        optimizer='SGD',
        lr0=0.01,
        lrf=0.0001,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        project='runs',
        name='yolov8s_train'
    )
    
    print("Huấn luyện hoàn tất! Kết quả đã lưu tại thư mục 'runs/yolov8s_train'.")
    
    # Đọc và vẽ biểu đồ nếu file tồn tại
    csv_path = os.path.join('runs', 'yolov8s_train', 'results.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        plt.figure(figsize=(10, 5))
        plt.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', color='green')
        plt.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', color='red')
        plt.title('Validation mAP over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('mAP')
        plt.legend()
        plt.savefig(os.path.join('runs', 'yolov8s_train', 'map_curve.png'))
        print("Đã xuất biểu đồ mAP curve.")

if __name__ == "__main__":
    main()