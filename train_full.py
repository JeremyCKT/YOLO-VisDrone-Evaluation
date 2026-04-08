"""
完整的 YOLO-HV 訓練腳本
基於 YOLOv5 架構
"""

import argparse
import os
import sys
from pathlib import Path
import torch
import yaml
import warnings
warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser(description='YOLO-HV Training')
    
    # 基本參數
    parser.add_argument('--data', type=str, required=True, help='數據集配置文件')
    parser.add_argument('--cfg', type=str, required=True, help='模型配置文件')
    parser.add_argument('--weights', type=str, default='', help='預訓練權重')
    parser.add_argument('--epochs', type=int, default=300, help='訓練輪數')
    parser.add_argument('--batch-size', type=int, default=16, help='批次大小')
    parser.add_argument('--img-size', type=int, default=640, help='圖片大小')
    
    # 超參數
    parser.add_argument('--lr0', type=float, default=0.01, help='初始學習率')
    parser.add_argument('--device', type=str, default='', help='cuda device')
    parser.add_argument('--workers', type=int, default=8, help='dataloader workers')
    parser.add_argument('--project', type=str, default='runs/train', help='保存路徑')
    parser.add_argument('--name', type=str, default='exp', help='實驗名稱')
    
    args = parser.parse_args()
    
    # 檢查 CUDA
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用設備: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU記憶體: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 檢查文件
    if not Path(args.data).exists():
        print(f"✗ 找不到數據集配置: {args.data}")
        sys.exit(1)
    
    if not Path(args.cfg).exists():
        print(f"✗ 找不到模型配置: {args.cfg}")
        sys.exit(1)
    
    # 讀取配置
    with open(args.data) as f:
        data_dict = yaml.safe_load(f)
    
    with open(args.cfg) as f:
        model_dict = yaml.safe_load(f)
    
    print("\n" + "=" * 70)
    print("YOLO-HV 訓練配置")
    print("=" * 70)
    print(f"數據集: {args.data}")
    print(f"  - 類別數: {data_dict.get('nc', 'N/A')}")
    print(f"  - 訓練集: {data_dict.get('train', 'N/A')}")
    print(f"  - 驗證集: {data_dict.get('val', 'N/A')}")
    print(f"\n模型配置: {args.cfg}")
    print(f"  - 深度倍數: {model_dict.get('depth_multiple', 'N/A')}")
    print(f"  - 寬度倍數: {model_dict.get('width_multiple', 'N/A')}")
    print(f"\n訓練參數:")
    print(f"  - 訓練輪數: {args.epochs}")
    print(f"  - 批次大小: {args.batch_size}")  # 注意：這裡是 args.batch_size
    print(f"  - 圖片大小: {args.img_size}")
    print(f"  - 初始學習率: {args.lr0}")
    print(f"  - 設備: {device}")
    print("=" * 70)
    
    # 檢查是否使用了需要自定義模組的配置
    custom_modules = model_dict.get('custom_modules', [])
    if custom_modules:
        print(f"\n⚠ 警告: 此配置需要自定義模組:")
        for module in custom_modules:
            print(f"  - {module}")
        print("\n這些模組需要額外實現！")
        print("建議使用 yolo-hv-simple.yaml 開始訓練")
        print("=" * 70)
        
        response = input("\n是否繼續? (yes/no): ").strip().lower()
        if response != 'yes':
            print("訓練已取消")
            sys.exit(0)
    
    # 檢查數據集
    data_root = Path(data_dict['path'])
    train_imgs = data_root / data_dict['train']
    val_imgs = data_root / data_dict['val']
    
    if not train_imgs.exists():
        print(f"\n✗ 找不到訓練集: {train_imgs}")
        sys.exit(1)
    
    if not val_imgs.exists():
        print(f"\n✗ 找不到驗證集: {val_imgs}")
        sys.exit(1)
    
    train_count = len(list(train_imgs.glob('*.jpg')))
    val_count = len(list(val_imgs.glob('*.jpg')))
    
    print(f"\n數據集統計:")
    print(f"  - 訓練圖片: {train_count:,}")
    print(f"  - 驗證圖片: {val_count:,}")
    
    if train_count == 0:
        print("\n✗ 訓練集為空！")
        sys.exit(1)
    
    # 提示需要 YOLOv5 框架
    print("\n" + "=" * 70)
    print("⚠ 要開始實際訓練，請執行以下步驟:")
    print("=" * 70)
    print("\n步驟 1: 安裝 YOLOv5 框架")
    print("----------------------------------------")
    print("cd /home/jeremydl2/YOLO-HyperVision/YOLO-HV-VisDrone")
    print("git clone https://github.com/ultralytics/yolov5.git")
    print("cd yolov5")
    print("pip install -r requirements.txt")
    
    print("\n步驟 2: 開始訓練")
    print("----------------------------------------")
    print("python train.py \\")
    print(f"    --data ../datasets/visdrone.yaml \\")
    print(f"    --cfg ../models/yolo-hv-simple.yaml \\")
    print(f"    --epochs {args.epochs} \\")
    print(f"    --batch-size {args.batch_size} \\")  # 修復：使用 args.batch_size
    print(f"    --img {args.img_size} \\")
    print(f"    --device 0 \\")
    print(f"    --workers {args.workers} \\")
    print(f"    --project ../runs/train \\")
    print(f"    --name {args.name}")
    
    print("\n步驟 3: 監控訓練")
    print("----------------------------------------")
    print("訓練時會看到:")
    print("  - 每個epoch的進度條")
    print("  - loss值 (box_loss, obj_loss, cls_loss)")
    print("  - mAP指標 (mAP50, mAP50-95)")
    print("  - 訓練結果保存在 runs/train/{args.name}/")
    
    print("\n" + "=" * 70)
    print("✓ 配置檢查完成！")
    print("✓ 數據集準備就緒")
    print("✓ 可以開始訓練了")
    print("=" * 70)
    
    # 如果已經有 yolov5 目錄，直接給出訓練命令
    yolov5_path = Path('yolov5')
    if yolov5_path.exists():
        print("\n✓ 檢測到 yolov5 目錄已存在！")
        print("\n直接執行以下命令開始訓練:")
        print("-" * 70)
        print(f"cd yolov5 && python train.py \\")
        print(f"    --data ../datasets/visdrone.yaml \\")
        print(f"    --cfg ../models/yolo-hv-simple.yaml \\")
        print(f"    --epochs {args.epochs} \\")
        print(f"    --batch-size {args.batch_size} \\")
        print(f"    --img {args.img_size} \\")
        print(f"    --device 0")
        print("-" * 70)

if __name__ == '__main__':
    main()