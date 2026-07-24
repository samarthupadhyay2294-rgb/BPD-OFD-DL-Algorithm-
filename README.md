# Fetal Ultrasound Landmark Detection & Biometric Estimation (BPD & OFD)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch)](https://pytorch.org/)
[![HRNet](https://img.shields.io/badge/Model-HRNet_W32-blue)](https://github.com/rwightman/pytorch-image-models)
[![Task](https://img.shields.io/badge/Task-Landmark_Detection-green)](#)

Deep Learning algorithm utilizing HRNet (`hrnet_w32` via PyTorch & `timm`) for high-resolution heatmap regression to detect key fetal cranial biometric landmark endpoints (**A, B, C, D**), enabling automatic calculation of:
- **BPD (Biparietal Diameter)**: Distance between point **A** and point **C**.
- **OFD (Occipitofrontal Diameter)**: Distance between point **B** and point **D**.

---

## 📌 Project Overview

Cranial biometric measurements such as BPD and OFD are essential indicators for fetal growth and health monitoring in obstetric ultrasound analysis. This project implements an end-to-end deep learning framework:
1. **Heatmap Generation**: Converts landmark ground-truth coordinates into high-resolution 2D Gaussian target heatmaps ($128 \times 128$).
2. **Backbone Architecture**: Uses **HRNet-W32** (`hrnet_w32`) to maintain high-resolution representations throughout the network.
3. **Training & Loss**: Optimized using MSE Loss over 20 epochs with Adam optimizer.
4. **Keypoint Decoding**: Argmax heat-map decoding to extract sub-pixel $(x, y)$ coordinates in original image space.
5. **Distance Metrics**: Calculation of BPD and OFD distances in pixels, with mean error evaluation on test data.

---

## 📁 Repository Structure

```
├── dl_model.ipynb        # Complete Jupyter notebook (Dataset loading, HRNet, Training, Eval)
├── best_hrnet.pth        # Saved PyTorch trained model weights (MSE Loss ~0.000548)
├── ground_truth.csv      # Ground truth annotations (Ax, Ay, Bx, By, Cx, Cy, Dx, Dy)
├── predictions.csv       # Generated test predictions (Landmark points, BPD, OFD)
├── images.zip            # Ultrasound images dataset archive
├── .gitignore            # Git ignore configuration
└── README.md             # Documentation
```

---

## 🚀 Model Architecture & Hyperparameters

- **Input Resolution**: $512 \times 512 \times 3$
- **Output Heatmaps**: $128 \times 128 \times 4$ (Stride 4 high-res branch)
- **Gaussian Sigma**: $\sigma = 2.0$
- **Loss Function**: Mean Squared Error (MSE Loss)
- **Optimizer**: Adam ($\text{lr} = 0.001$)
- **Batch Size**: 8
- **Validation Loss Achieved**: `0.000548`

---

## 📈 Quantitative Evaluation Results

| Metric | Error (Pixels) |
|---|---|
| **Mean Euclidean Landmark Error** | `56.07 px` |
| **Average BPD Error** | `27.78 px` |
| **Average OFD Error** | `41.94 px` |

---

## 🛠️ Installation & Usage

1. **Clone the repository**:
   ```bash
   git clone https://github.com/samarthupadhyay2294-rgb/BPD-OFD-DL-Algorithm-.git
   cd BPD-OFD-DL-Algorithm-
   ```

2. **Install dependencies**:
   ```bash
   pip install torch torchvision timm albumentations opencv-python pandas numpy matplotlib tqdm
   ```

3. **Run the Jupyter Notebook**:
   ```bash
   jupyter notebook dl_model.ipynb
   ```

---

## 🤝 Citation & Credits
Developed as part of Deep Learning research for automated fetal biometrics estimation from medical ultrasound imagery.
