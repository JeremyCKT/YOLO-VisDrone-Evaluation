import os
import shutil
from pathlib import Path
from tqdm import tqdm

base_dir = Path('./datasets')
visdrone_dir = base_dir / 'VisDrone'
class_names = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']

def convert_annotation(anno_path):
    """轉換標註為YOLO格式"""
    yolo_lines = []
    if not anno_path.exists():
        return yolo_lines
    
    with open(anno_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 6:
                continue
            
            x, y, w, h = map(float, parts[:4])
            category = int(parts[5])
            
            # 跳過ignored(0)和others(11)
            if category == 0 or category == 11 or w <= 0 or h <= 0:
                continue
            
            # 轉YOLO格式
            class_id = category - 1
            x_center = (x + w/2) / 1920
            y_center = (y + h/2) / 1080
            norm_w = w / 1920
            norm_h = h / 1080
            
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
    
    return yolo_lines

print("=" * 70)
print("VisDrone格式轉換工具")
print("=" * 70)

for split in ['train', 'val']:
    print(f"\n處理 {split} 集...")
    
    src_img = visdrone_dir / f'VisDrone2019-DET-{split}' / 'images'
    src_anno = visdrone_dir / f'VisDrone2019-DET-{split}' / 'annotations'
    
    if not src_img.exists():
        print(f"✗ 找不到 {src_img}")
        continue
    
    dst_img = visdrone_dir / 'images' / split
    dst_label = visdrone_dir / 'labels' / split
    
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_label.mkdir(parents=True, exist_ok=True)
    
    img_files = list(src_img.glob('*.jpg'))
    print(f"找到 {len(img_files)} 張圖片")
    
    total_boxes = 0
    for img_file in tqdm(img_files, desc=f"轉換{split}"):
        # 複製圖片
        shutil.copy2(img_file, dst_img / img_file.name)
        
        # 轉換標註
        anno_file = src_anno / img_file.name.replace('.jpg', '.txt')
        if anno_file.exists():
            yolo_lines = convert_annotation(anno_file)
            total_boxes += len(yolo_lines)
            
            label_file = dst_label / img_file.name.replace('.jpg', '.txt')
            with open(label_file, 'w') as f:
                f.write('\n'.join(yolo_lines))
    
    print(f"✓ {split}集完成: {len(img_files)} 張圖片, {total_boxes:,} 個標註框")

# 創建配置文件
yaml_path = base_dir / 'visdrone.yaml'
with open(yaml_path, 'w') as f:
    f.write(f"""# VisDrone 2019 Dataset Configuration
path: {visdrone_dir.absolute()}
train: images/train
val: images/val

nc: 10
names: {class_names}
""")

print(f"\n✓ 配置文件: {yaml_path}")
print("\n=" * 70)
print("✓ 轉換完成！")
print("=" * 70)
print(f"\n下一步: python train.py --data {yaml_path} --cfg models/yolo-hv-simple.yaml --epochs 100")