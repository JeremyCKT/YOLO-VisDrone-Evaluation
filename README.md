# YOLOv8-YOLOv11 Systematic Evaluation on VisDrone Dataset

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-red)

## 📄 Paper

**Systematic Evaluation of YOLOv8-v11 for Small Object Detection in Drone Imagery**

*Published in: Applied Sciences, 2025*

- **Authors:** [Your Names]
- **DOI:** [Your DOI]
- **arXiv:** [arXiv link if available]

---

## 🎯 Project Overview

This repository contains the complete experimental code and analysis scripts 
for our systematic evaluation of YOLO architectures (v8/v9/v10/v11) on 
drone-based small object detection using the VisDrone-2019 dataset.

### Key Findings

1. **Capacity Scaling Laws:** Diminishing returns pattern consistent across 
   all YOLO generations (s→m→l)
   
2. **Resolution Priority:** Input resolution scaling (+25%) outperforms 
   architectural modifications (+6%) by 4×

3. **Capacity Threshold:** ~150 training images per million parameters; 
   beyond this threshold, training becomes unstable

4. **Cross-Architecture Validation:** Findings validated across YOLOv8, 
   YOLOv9, YOLOv10, and YOLOv11

---

## 📊 Main Results Summary

| Model | Params | GFLOPs | mAP₅₀ | Notes |
|-------|--------|--------|-------|-------|
| YOLOv8s | 11M | 28.6 | 6.12% | Baseline |
| YOLOv8m | 26M | 78.9 | 9.71% | +59% gain |
| YOLOv8l | 44M | 165 | 12.7% | +31% gain (optimal) |
| YOLOv8l@1280 | 44M | 660 | 15.9% | +25% from resolution |
| YOLOv8x | 68M | 258 | 7.32% | ❌ Training failure |

Full results available in `experiments/results_summary.csv`

---

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.8+
# CUDA 11.8+ (for GPU training)
# 32GB+ RAM recommended
# 24GB+ VRAM for large models
```

### Installation

```bash
# Clone repository
git clone https://github.com/[YourUsername]/YOLO-VisDrone-Evaluation.git
cd YOLO-VisDrone-Evaluation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset Preparation

1. Download VisDrone-2019 dataset:
   - [Official Website](http://aiskyeye.com/download/object-detection-2/)

2. Organize dataset:
```bash
data/
└── VisDrone/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

3. Verify configuration:
```bash
python scripts/verify_dataset.py
```

---

## 🔬 Reproduce Experiments

### 1. Capacity Scaling Experiments

```bash
# Train YOLOv8 variants (s/m/l)
bash scripts/train_yolov8_capacity.sh

# Expected runtime: ~40 GPU hours
# Results saved to: runs/capacity_scaling/
```

### 2. Resolution Scaling Experiments

```bash
# Compare 640 vs 1280 resolution
bash scripts/train_yolov8_resolution.sh

# Expected runtime: ~30 GPU hours
```

### 3. Cross-Architecture Validation

```bash
# Train YOLOv9/v10/v11 for comparison
bash scripts/train_cross_architecture.sh

# Expected runtime: ~60 GPU hours
```

### 4. Failure Mode Analysis

```bash
# Test YOLOv8x with BatchNorm and GroupNorm
bash scripts/train_yolov8x_ablation.sh

# Expected runtime: ~30 GPU hours
```

---

## 📈 Analysis and Visualization

### Generate All Results Tables

```bash
# Extract metrics from training logs
python analysis/extract_results.py --input runs/ --output results/

# Generate LaTeX tables for paper
python analysis/generate_tables.py --format latex

# Generate plots
python analysis/plot_capacity_scaling.py
python analysis/plot_resolution_comparison.py
```

### Statistical Analysis

```bash
# Run statistical tests (t-tests, ANOVA)
python analysis/statistical_analysis.py --results results/summary.csv
```

---

## 📁 Repository Structure
---

## 🔧 Key Scripts

### Training Scripts

- `scripts/train_yolov8.sh` - Train single YOLOv8 model
- `scripts/train_all_capacity.sh` - Train all capacity variants
- `scripts/train_cross_architecture.sh` - Cross-architecture validation

### Analysis Scripts

- `analysis/extract_results.py` - Extract metrics from logs
- `analysis/generate_tables.py` - Generate paper tables
- `analysis/plot_*.py` - Visualization scripts

### Utility Scripts

- `scripts/verify_dataset.py` - Verify dataset integrity
- `scripts/monitor_training.sh` - Real-time training monitor
- `scripts/validate_all.sh` - Batch validation

---

## 💡 Usage Tips

### For Quick Experiments (Testing)

```bash
# Train for 10 epochs only (for code testing)
yolo detect train model=yolov8s.pt data=data/visdrone.yaml \
    epochs=10 imgsz=640 batch=16 device=0
```

### For Full Reproduction

```bash
# Use our exact settings (300 epochs)
bash scripts/reproduce_paper_results.sh
```

### For Custom Experiments

```bash
# Modify configs/custom_experiment.yaml
# Then run:
python scripts/train_custom.py --config configs/custom_experiment.yaml
```

---

## 📊 Expected Results

After running all experiments, you should obtain:

- **Capacity Scaling:** s→m (+59%), m→l (+31%) relative gains
- **Resolution Scaling:** 640→1280 gives +25% relative gain
- **YOLOv8x Failure:** ~7% mAP (vs. 12.7% for YOLOv8l)
- **GroupNorm Fix:** ~14% mAP for YOLOv8x with GroupNorm

Results may vary by ±1-2% due to random initialization.

---

## 🐛 Troubleshooting

### Common Issues

**Issue 1: CUDA Out of Memory**
```bash
# Solution: Reduce batch size
yolo detect train ... batch=8  # or smaller
```

**Issue 2: Training Not Converging**
```bash
# Solution: Check learning rate and batch size
# For small batches, reduce learning rate
```

**Issue 3: YOLOv8x Training Unstable**
```bash
# Expected behavior! See paper Section 3.4
# Use GroupNorm variant instead
```

### Getting Help

- Check `experiments/troubleshooting.md`
- Open an issue on GitHub
- Contact: [Your Email]

---

## 📖 Citation

If you use this code or our findings, please cite:

```bibtex
@article{your2025systematic,
  title={Systematic Evaluation of YOLOv8-v11 for Small Object Detection in Drone Imagery},
  author={Your Names},
  journal={Applied Sciences},
  year={2025},
  volume={XX},
  number={X},
  pages={XXX--XXX},
  doi={XXX}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

---

## 📜 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

---

## 🙏 Acknowledgments

- **Dataset:** VisDrone team for providing the benchmark
- **Framework:** Ultralytics YOLO implementation
- **Computing:** [Your Institution/Cluster]
- **Funding:** [If applicable]

---

## 📞 Contact

**Author:** [Your Name]
- **Email:** [Your Email]
- **Institution:** [Your Institution]
- **Google Scholar:** [Link]
- **GitHub:** [Your GitHub Profile]

---

## 📅 Project Status

- ✅ Paper accepted (Applied Sciences, 2025)
- ✅ Code cleaned and documented
- ✅ Results reproducible
- 🔄 Ongoing: Extended experiments on additional datasets

Last Updated: [Date]

