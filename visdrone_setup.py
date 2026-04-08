import os
import zipfile
import shutil
from pathlib import Path
from tqdm import tqdm
import argparse

class VisDroneSetup:
    def __init__(self, base_dir='./datasets'):
        self.base_dir = Path(base_dir)
        self.visdrone_dir = self.base_dir / 'VisDrone'
        self.visdrone_dir.mkdir(parents=True, exist_ok=True)
        
        # VisDrone的10個類別 (類別ID從1-10)
        self.class_names = [
            'pedestrian',      # 1
            'people',          # 2
            'bicycle',         # 3
            'car',            # 4
            'van',            # 5
            'truck',          # 6
            'tricycle',       # 7
            'awning-tricycle', # 8
            'bus',            # 9
            'motor'           # 10
        ]
        
        print("=" * 70)
        print("VisDrone 2019 資料集設置工具")
        print("=" * 70)
    
    def extract_zip_files(self):
        """解壓縮zip檔案"""
        print("\n步驟1: 解壓縮檔案...")
        
        zip_files = list(self.visdrone_dir.glob('*.zip'))
        
        if not zip_files:
            print(f"⚠ 在 {self.visdrone_dir} 找不到zip檔案")
            print("請確認zip檔案是否放在正確位置")
            return False
        
        for zip_path in zip_files:
            print(f"\n正在解壓: {zip_path.name}")
            try:
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    # 顯示解壓進度
                    members = zip_ref.namelist()
                    for member in tqdm(members, desc=f"解壓 {zip_path.name}"):
                        zip_ref.extract(member, self.visdrone_dir)
                
                print(f"✓ {zip_path.name} 解壓完成")
            except Exception as e:
                print(f"✗ 解壓失敗: {e}")
                return False
        
        print("\n✓ 所有檔案解壓完成")
        return True
    
    def convert_visdrone_annotation(self, anno_path, img_width=1920, img_height=1080):
        """
        轉換單個VisDrone標註文件為YOLO格式
        
        VisDrone格式: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
        YOLO格式: <class_id> <x_center> <y_center> <width> <height> (歸一化0-1)
        """
        yolo_annotations = []
        
        if not anno_path.exists():
            return yolo_annotations
        
        with open(anno_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                
                # 跳過空行和註解
                if not line or line.startswith('#') or line.startswith('%'):
                    continue
                
                try:
                    parts = line.split(',')
                    if len(parts) < 8:
                        continue
                    
                    bbox_left = float(parts[0])
                    bbox_top = float(parts[1])
                    bbox_width = float(parts[2])
                    bbox_height = float(parts[3])
                    score = int(parts[4])  # 置信度分數
                    category = int(parts[5])  # 物體類別
                    truncation = int(parts[6])  # 截斷程度
                    occlusion = int(parts[7])  # 遮擋程度
                    
                    # 過濾條件
                    # category=0: ignored regions
                    # category=11: others
                    if category == 0 or category == 11:
                        continue
                    
                    # 忽略無效的邊界框
                    if bbox_width <= 0 or bbox_height <= 0:
                        continue
                    
                    # VisDrone類別從1開始，YOLO從0開始
                    class_id = category - 1
                    
                    # 計算YOLO格式的中心點坐標和寬高 (歸一化)
                    x_center = (bbox_left + bbox_width / 2) / img_width
                    y_center = (bbox_top + bbox_height / 2) / img_height
                    norm_width = bbox_width / img_width
                    norm_height = bbox_height / img_height
                    
                    # 確保數值在合理範圍內
                    x_center = max(0.0, min(1.0, x_center))
                    y_center = max(0.0, min(1.0, y_center))
                    norm_width = max(0.0, min(1.0, norm_width))
                    norm_height = max(0.0, min(1.0, norm_height))
                    
                    # 格式: class x_center y_center width height
                    yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}"
                    yolo_annotations.append(yolo_line)
                    
                except (ValueError, IndexError) as e:
                    # 跳過格式錯誤的行
                    continue
        
        return yolo_annotations
    
    def organize_dataset(self, splits=['train', 'val']):
        """組織資料集為YOLO格式的目錄結構"""
        print("\n步驟2: 轉換為YOLO格式並組織目錄結構...")
        
        for split in splits:
            print(f"\n處理 {split} 集...")
            
            # 原始路徑
            source_dir = self.visdrone_dir / f'VisDrone2019-DET-{split}'
            source_img_dir = source_dir / 'images'
            source_anno_dir = source_dir / 'annotations'
            
            if not source_img_dir.exists():
                print(f"⚠ 找不到 {source_img_dir}")
                print(f"請確認解壓後的目錄結構")
                continue
            
            # 目標路徑
            target_img_dir = self.visdrone_dir / 'images' / split
            target_label_dir = self.visdrone_dir / 'labels' / split
            
            target_img_dir.mkdir(parents=True, exist_ok=True)
            target_label_dir.mkdir(parents=True, exist_ok=True)
            
            # 獲取所有圖片
            img_files = sorted(source_img_dir.glob('*.jpg'))
            print(f"找到 {len(img_files)} 張圖片")
            
            if len(img_files) == 0:
                print(f"⚠ {split}集沒有找到圖片！")
                continue
            
            # 處理每張圖片及其標註
            successful = 0
            failed = 0
            
            for img_file in tqdm(img_files, desc=f"轉換{split}集"):
                try:
                    # 複製圖片
                    target_img_path = target_img_dir / img_file.name
                    if not target_img_path.exists():
                        shutil.copy2(img_file, target_img_path)
                    
                    # 轉換標註
                    anno_file = source_anno_dir / img_file.name.replace('.jpg', '.txt')
                    
                    if anno_file.exists():
                        yolo_annotations = self.convert_visdrone_annotation(anno_file)
                        
                        # 寫入YOLO格式標註
                        label_file = target_label_dir / img_file.name.replace('.jpg', '.txt')
                        with open(label_file, 'w', encoding='utf-8') as f:
                            f.write('\n'.join(yolo_annotations))
                        
                        successful += 1
                    else:
                        # 即使沒有標註也創建空文件
                        label_file = target_label_dir / img_file.name.replace('.jpg', '.txt')
                        label_file.touch()
                        
                except Exception as e:
                    failed += 1
                    print(f"\n處理失敗 {img_file.name}: {e}")
            
            print(f"✓ {split}集處理完成: 成功 {successful}, 失敗 {failed}")
        
        print("\n✓ 資料集組織完成")
    
    def create_yaml_config(self):
        """創建YOLO訓練配置文件"""
        print("\n步驟3: 創建配置文件...")
        
        yaml_path = self.base_dir / 'visdrone.yaml'
        
        yaml_content = f"""# VisDrone 2019 Dataset Configuration for YOLO
# Dataset: https://github.com/VisDrone/VisDrone-Dataset

# Dataset paths (relative to this file)
path: {self.visdrone_dir.absolute()}  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/val      # val images (relative to 'path')

# Classes (10 classes)
nc: 10  # number of classes
names: {self.class_names}

# Dataset Statistics
# Training images: 6471
# Validation images: 548
# Original image size: 1920x1080
# Recommended input size: 640x640

# Training hyperparameters (based on YOLO-HV paper)
# lr0: 0.01          # initial learning rate
# box: 0.05          # box loss gain
# cls: 0.3           # cls loss gain
# obj: 0.7           # obj loss gain
# warmup_epochs: 3   # warmup epochs
# epochs: 300        # total training epochs
"""
        
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        
        print(f"✓ 配置文件已創建: {yaml_path}")
        return yaml_path
    
    def verify_dataset(self):
        """驗證資料集完整性"""
        print("\n步驟4: 驗證資料集...")
        
        results = {}
        
        for split in ['train', 'val']:
            img_dir = self.visdrone_dir / 'images' / split
            label_dir = self.visdrone_dir / 'labels' / split
            
            if not img_dir.exists():
                print(f"✗ {split}集圖片目錄不存在")
                continue
            
            img_files = list(img_dir.glob('*.jpg'))
            label_files = list(label_dir.glob('*.txt'))
            
            # 檢查標註配對
            missing_labels = 0
            empty_labels = 0
            total_boxes = 0
            
            for img_file in img_files:
                label_file = label_dir / img_file.name.replace('.jpg', '.txt')
                
                if not label_file.exists():
                    missing_labels += 1
                else:
                    # 統計標註框數量
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                        if len(lines) == 0:
                            empty_labels += 1
                        total_boxes += len(lines)
            
            results[split] = {
                'images': len(img_files),
                'labels': len(label_files),
                'missing_labels': missing_labels,
                'empty_labels': empty_labels,
                'total_boxes': total_boxes
            }
        
        # 顯示統計
        print("\n" + "=" * 70)
        print("資料集統計:")
        print("=" * 70)
        
        for split, stats in results.items():
            print(f"\n{split.upper()}集:")
            print(f"  圖片數量:     {stats['images']:,}")
            print(f"  標註文件數:   {stats['labels']:,}")
            print(f"  缺少標註:     {stats['missing_labels']}")
            print(f"  空標註文件:   {stats['empty_labels']}")
            print(f"  總標註框數:   {stats['total_boxes']:,}")
            
            if stats['images'] > 0:
                avg_boxes = stats['total_boxes'] / stats['images']
                print(f"  平均框/圖片:  {avg_boxes:.2f}")
            
            # 驗證狀態
            if stats['missing_labels'] == 0:
                print(f"  狀態: ✓ 完整")
            else:
                print(f"  狀態: ⚠ 有{stats['missing_labels']}個缺失")
        
        return results
    
    def show_sample_info(self):
        """顯示一些樣本信息"""
        print("\n步驟5: 顯示樣本信息...")
        
        train_img_dir = self.visdrone_dir / 'images' / 'train'
        train_label_dir = self.visdrone_dir / 'labels' / 'train'
        
        if not train_img_dir.exists():
            return
        
        # 隨機選擇一個樣本
        img_files = list(train_img_dir.glob('*.jpg'))
        if img_files:
            sample_img = img_files[0]
            sample_label = train_label_dir / sample_img.name.replace('.jpg', '.txt')
            
            print(f"\n樣本文件: {sample_img.name}")
            
            if sample_label.exists():
                with open(sample_label, 'r') as f:
                    lines = f.readlines()
                    print(f"標註框數量: {len(lines)}")
                    
                    # 統計各類別數量
                    class_counts = {}
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            class_counts[class_id] = class_counts.get(class_id, 0) + 1
                    
                    print("\n類別分佈:")
                    for class_id, count in sorted(class_counts.items()):
                        class_name = self.class_names[class_id]
                        print(f"  {class_name}: {count}")
    
    def cleanup_original_files(self, keep_zips=True):
        """清理原始解壓文件(可選)"""
        print("\n是否要清理原始解壓的文件夾？(保留整理好的images和labels)")
        response = input("輸入 'yes' 確認清理，其他輸入跳過: ").strip().lower()
        
        if response == 'yes':
            print("\n清理中...")
            for item in self.visdrone_dir.iterdir():
                if item.is_dir() and item.name.startswith('VisDrone2019-DET-'):
                    print(f"刪除: {item}")
                    shutil.rmtree(item)
                elif not keep_zips and item.suffix == '.zip':
                    print(f"刪除: {item}")
                    item.unlink()
            print("✓ 清理完成")
        else:
            print("跳過清理")

def main():
    parser = argparse.ArgumentParser(description='VisDrone資料集設置工具')
    parser.add_argument('--base-dir', default='./datasets', 
                        help='資料集基礎目錄 (預設: ./datasets)')
    parser.add_argument('--skip-extract', action='store_true',
                        help='跳過解壓步驟')
    parser.add_argument('--cleanup', action='store_true',
                        help='自動清理原始文件')
    
    args = parser.parse_args()
    
    # 創建設置對象
    setup = VisDroneSetup(base_dir=args.base_dir)
    
    print(f"\n工作目錄: {setup.visdrone_dir.absolute()}")
    print(f"請確認以下zip檔案位於該目錄:")
    print("  - VisDrone2019-DET-train.zip")
    print("  - VisDrone2019-DET-val.zip")
    print()
    
    input("按Enter繼續...")
    
    # 執行步驟
    if not args.skip_extract:
        if not setup.extract_zip_files():
            print("\n解壓失敗，請檢查檔案")
            return
    
    setup.organize_dataset(['train', 'val'])
    yaml_path = setup.create_yaml_config()
    results = setup.verify_dataset()
    setup.show_sample_info()
    
    if args.cleanup:
        setup.cleanup_original_files()
    
    # 完成總結
    print("\n" + "=" * 70)
    print("✓ VisDrone資料集設置完成！")
    print("=" * 70)
    print(f"\n資料集位置: {setup.visdrone_dir.absolute()}")
    print(f"配置文件: {yaml_path.absolute()}")
    print(f"\n目錄結構:")
    print(f"  {setup.visdrone_dir.name}/")
    print(f"  ├── images/")
    print(f"  │   ├── train/  ({results.get('train', {}).get('images', 0):,} 張)")
    print(f"  │   └── val/    ({results.get('val', {}).get('images', 0):,} 張)")
    print(f"  └── labels/")
    print(f"      ├── train/  ({results.get('train', {}).get('labels', 0):,} 個)")
    print(f"      └── val/    ({results.get('val', {}).get('labels', 0):,} 個)")
    
    print(f"\n下一步: 開始訓練")
    print(f"  python train.py --data {yaml_path} --cfg models/yolo-hv.yaml --epochs 300")
    print("=" * 70)

if __name__ == '__main__':
    main()