# CIFAR-10 Image Classification using CNN

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A deep learning project implementing a Convolutional Neural Network (CNN) for multi-class image classification on the CIFAR-10 dataset using PyTorch.

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Author](#author)

## 🎯 Overview

This project implements a custom CNN architecture to classify images from the CIFAR-10 dataset into 10 different categories. The model achieves **74.11% test accuracy** through systematic training and hyperparameter optimization.

### Key Features
- Custom 3-layer CNN architecture with progressive feature extraction
- Data preprocessing pipeline with normalization and augmentation
- Training loop with Adam optimizer and Cross-Entropy loss
- Model evaluation and performance metrics
- Clean, modular, and well-documented code

## 📊 Dataset

**CIFAR-10** consists of 60,000 32x32 color images in 10 classes:
- 50,000 training images
- 10,000 test images

**Classes:**
- Airplane ✈️
- Automobile 🚗
- Bird 🐦
- Cat 🐱
- Deer 🦌
- Dog 🐕
- Frog 🐸
- Horse 🐴
- Ship 🚢
- Truck 🚚

The dataset is automatically downloaded using `torchvision.datasets`.

## 🏗️ Model Architecture

### CNN Architecture
```
Input (3x32x32)
    ↓
Conv2d(3→32) + ReLU + MaxPool2d(2x2)
    ↓
Conv2d(32→64) + ReLU + MaxPool2d(2x2)
    ↓
Conv2d(64→128) + ReLU + MaxPool2d(2x2)
    ↓
Flatten
    ↓
Linear(2048→256) + ReLU
    ↓
Linear(256→10)
    ↓
Output (10 classes)
```

### Layer Details
| Layer | Type | Input Channels | Output Channels | Kernel Size | Padding |
|-------|------|----------------|-----------------|-------------|---------|
| Conv1 | Conv2d | 3 | 32 | 3x3 | 1 |
| Pool1 | MaxPool2d | - | - | 2x2 | - |
| Conv2 | Conv2d | 32 | 64 | 3x3 | 1 |
| Pool2 | MaxPool2d | - | - | 2x2 | - |
| Conv3 | Conv2d | 64 | 128 | 3x3 | 1 |
| Pool3 | MaxPool2d | - | - | 2x2 | - |
| FC1 | Linear | 2048 | 256 | - | - |
| FC2 | Linear | 256 | 10 | - | - |

**Total Parameters:** ~1.2M

## 📈 Results

### Training Performance
- **Training Epochs:** 10
- **Batch Size:** 64
- **Optimizer:** Adam
- **Loss Function:** Cross-Entropy Loss
- **Final Test Accuracy:** 74.11%

### Training Loss Progression
| Epoch | Training Loss |
|-------|---------------|
| 1 | 1.3768 |
| 2 | 0.9287 |
| 3 | 0.7360 |
| 4 | 0.6124 |
| 5 | 0.5012 |
| 6 | 0.4059 |
| 7 | 0.3212 |
| 8 | 0.2442 |
| 9 | 0.1882 |
| 10 | 0.1446 |

### Performance Metrics
```
Test Accuracy: 74.11%
Improvement over baseline: ~15%
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/Kareena-Shaik03/cifar10-cnn-classification.git
cd cifar10-cnn-classification
```

2. **Create virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Training the Model

```bash
python train.py
```

### Running Inference

```bash
python predict.py --image path/to/image.png
```

### Using in Jupyter Notebook

```python
# Load the trained model
import torch
from model import CNN

model = CNN()
model.load_state_dict(torch.load('models/cifar10_cnn.pth'))
model.eval()

# Make predictions
# See notebooks/demo.ipynb for complete example
```

## 📁 Project Structure

```
cifar10-cnn-classification/
│
├── data/                      # Dataset directory (auto-downloaded)
│   └── DEEPLEARNING/
│
├── models/                    # Saved model checkpoints
│   └── cifar10_cnn.pth
│
├── notebooks/                 # Jupyter notebooks
│   ├── cnn_miniproject.ipynb # Main training notebook
│   └── demo.ipynb            # Inference demo
│
├── src/                       # Source code
│   ├── __init__.py
│   ├── model.py              # CNN model definition
│   ├── dataset.py            # Data loading and preprocessing
│   ├── train.py              # Training script
│   └── utils.py              # Helper functions
│
├── results/                   # Training results and visualizations
│   ├── loss_curves.png
│   └── confusion_matrix.png
│
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation
└── LICENSE                    # MIT License
```

## 🛠️ Technical Stack

- **Deep Learning Framework:** PyTorch 2.0+
- **Data Processing:** torchvision, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Development:** Jupyter Notebook, Google Colab

## 🔮 Future Improvements

- [ ] Implement data augmentation (rotation, flipping, cropping)
- [ ] Add batch normalization and dropout for better generalization
- [ ] Experiment with transfer learning (ResNet, VGG)
- [ ] Implement learning rate scheduling
- [ ] Add tensorboard for training visualization
- [ ] Deploy model as REST API using FastAPI
- [ ] Create web interface for real-time predictions
- [ ] Experiment with different optimizers (SGD with momentum, AdamW)
- [ ] Implement ensemble methods for improved accuracy
- [ ] Add model interpretability (Grad-CAM visualization)

## 📊 Model Comparison

| Model | Test Accuracy | Parameters | Training Time |
|-------|---------------|------------|---------------|
| Custom CNN (This) | 74.11% | 1.2M | ~10 min |
| Baseline (Simple NN) | ~60% | - | - |
| Target (Future) | >80% | - | - |

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Kareena Shaik**

- LinkedIn: [linkedin.com/in/kareena-shaik](https://linkedin.com/in/kareena-shaik)
- GitHub: [@Kareena-Shaik03](https://github.com/Kareena-Shaik03)
- Email: shaik.kareena03@gmail.com

## 🙏 Acknowledgments

- CIFAR-10 dataset creators
- PyTorch community and documentation
- Inspiration from various CNN architectures (LeNet, AlexNet, VGG)

## 📚 References

- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Deep Learning Book by Ian Goodfellow](https://www.deeplearningbook.org/)

---

⭐ If you found this project helpful, please consider giving it a star!

**Last Updated:** January 2025
