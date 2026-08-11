import os
import shutil
import random
import yaml
from collections import defaultdict

def main():
    # Cấu hình đường dẫn (Chạy từ thư mục gốc của project)
    dataset_path = './dataset'
    img_train_src = os.path.join(dataset_path, 'images', 'train', 'Data_Images')
    lbl_train_src = os.path.join(dataset_path, 'labels', 'train', 'Data_Images')

    if not os.path.exists(img_train_src):
        print(f"Không tìm thấy thư mục {img_train_src}. Vui lòng kiểm tra lại dữ liệu.")
        return

    # Tạo các thư mục đích mới
    splits = ['train', 'val', 'test']
    for split in splits:
        os.makedirs(os.path.join(dataset_path, 'images_split', split), exist_ok=True)
        os.makedirs(os.path.join(dataset_path, 'labels_split', split), exist_ok=True)

    print("Đang quét và gom nhóm các trang theo tài liệu (Document-level grouping)...")
    document_groups = defaultdict(list)

    for doc_type in os.listdir(img_train_src):
        type_dir = os.path.join(img_train_src, doc_type)
        if os.path.isdir(type_dir):
            for img_file in os.listdir(type_dir):
                if img_file.endswith('.jpg'):
                    doc_id = img_file.split('_page_')[0]
                    document_groups[doc_id].append({
                        'type': doc_type,
                        'img_name': img_file,
                        'lbl_name': img_file.replace('.jpg', '.txt')
                    })

    doc_ids = list(document_groups.keys())
    random.seed(42)
    random.shuffle(doc_ids)

    total_images = sum(len(pages) for pages in document_groups.values())
    target_train = int(total_images * 0.70)
    target_val = int(total_images * 0.20)

    train_count, val_count, test_count = 0, 0, 0
    print(f"Tổng số trang ảnh tìm thấy: {total_images}")

    for doc_id in doc_ids:
        pages = document_groups[doc_id]
        num_pages = len(pages)
        
        if train_count < target_train:
            current_split = 'train'
            train_count += num_pages
        elif val_count < target_val:
            current_split = 'val'
            val_count += num_pages
        else:
            current_split = 'test'
            test_count += num_pages
            
        for page in pages:
            src_img = os.path.join(img_train_src, page['type'], page['img_name'])
            src_lbl = os.path.join(lbl_train_src, page['type'], page['lbl_name'])
            
            dst_img_dir = os.path.join(dataset_path, 'images_split', current_split, page['type'])
            dst_lbl_dir = os.path.join(dataset_path, 'labels_split', current_split, page['type'])
            os.makedirs(dst_img_dir, exist_ok=True)
            os.makedirs(dst_lbl_dir, exist_ok=True)
            
            if os.path.exists(src_img):
                shutil.move(src_img, os.path.join(dst_img_dir, page['img_name']))
            if os.path.exists(src_lbl):
                shutil.move(src_lbl, os.path.join(dst_lbl_dir, page['lbl_name']))

    # Xóa thư mục cũ và đổi tên thư mục mới
    shutil.rmtree(os.path.join(dataset_path, 'images'))
    shutil.rmtree(os.path.join(dataset_path, 'labels'))
    os.rename(os.path.join(dataset_path, 'images_split'), os.path.join(dataset_path, 'images'))
    os.rename(os.path.join(dataset_path, 'labels_split'), os.path.join(dataset_path, 'labels'))

    # Tạo file data.yaml
    yaml_file_path = 'data.yaml'
    data_yaml_content = {
        'path': os.path.abspath(dataset_path),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {
            0: 'so_hieu',
            1: 'ngay_ban_hanh',
            2: 'trich_yeu',
            3: 'nguoi_ky'
        }
    }
    with open(yaml_file_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_yaml_content, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    print("Đã chia tách thành công và tạo file data.yaml!")

if __name__ == "__main__":
    main()