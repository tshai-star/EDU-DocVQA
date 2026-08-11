import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

    label_dir = os.path.join(".", "dataset", "labels", "train")
    output_dir = "dataset_stats_output"
    os.makedirs(output_dir, exist_ok=True)

    class_names = {0: "so_hieu", 1: "ngay_ban_hanh", 2: "trich_yeu", 3: "nguoi_ky"}
    data = []

    print("Đang phân tích dữ liệu hộp bao (Bounding Boxes)...")
    if not os.path.exists(label_dir):
        print(f"Lỗi: Không tìm thấy thư mục {label_dir}")
        return

    for root, dirs, files in os.walk(label_dir):
        for file in files:
            if file.endswith(".txt"):
                file_path = os.path.join(root, file)
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            x, y, w, h = map(float, parts[1:])
                            data.append({
                                'Class_Name': class_names.get(class_id, "Unknown"),
                                'X_Center': x, 'Y_Center': y,
                                'Width': w, 'Height': h,
                                'Area': w * h, 
                                'Aspect_Ratio': w / h if h > 0 else 0
                            })

    df = pd.DataFrame(data)

    # In Bảng Thống kê
    print("\n--- BẢNG THỐNG KÊ SỐ LƯỢNG ---")
    count_df = df['Class_Name'].value_counts().reset_index()
    count_df.columns = ['Nhãn', 'Số lượng']
    print(count_df.to_markdown(index=False))

    # Lưu biểu đồ phân phối không gian
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=df, x='X_Center', y='Y_Center', hue='Class_Name', alpha=0.6, s=50)
    plt.xlim(0, 1)
    plt.ylim(1, 0)
    plt.title("Spatial Distribution of Target Fields", fontweight='bold')
    plt.savefig(os.path.join(output_dir, "spatial_distribution.png"), dpi=300)
    plt.close()
    
    print(f"Hoàn tất! Các biểu đồ và số liệu đã lưu tại: {output_dir}")

if __name__ == "__main__":
    main()