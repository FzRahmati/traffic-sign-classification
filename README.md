# Traffic Sign Classification

This project includes three different approaches to classify traffic signs using machine learning and deep learning models:

1. **MLPClassifier (Basic)** – A simple multi-layer perceptron using scikit-learn.
2. **MLPClassifier with Epochs** – Training with incremental updates using `partial_fit`.
3. **CNN (PyTorch)** – A convolutional neural network built with PyTorch for higher accuracy.

---

## 📂 Project Structure
```
traffic-sign-classification/
├── code/
│   ├── mlp_classifier_basic.py
│   ├── mlp_classifier_epochs.py
│   └── cnn_pytorch.py
├── Traffic sign dataset/   (you need to add this manually)
|   ├── 1 (test set)
|   └── 2 (train test)
├── requirements.txt
└── README.md
```
---

## 📥 Dataset
The dataset is too large to store directly on GitHub.  
You can download it from the following link:

👉 [Download Dataset from Google Drive](https://drive.google.com/drive/folders/1xsbqId8X_YkanMY9c53mTmv7a_uuMXCq?usp=sharing)

After downloading, place the extracted folders inside a `dataset/` directory.
---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/USERNAME/traffic-sign-classification.git
   cd traffic-sign-classification
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Add the dataset:  
   Place the dataset in the following structure:
   ```
   Traffic sign dataset/
   ├── 1   (test set)
   └── 2   (training set)
   ```

4. Run each model:
   ```bash
   python code/mlp_classifier_basic.py
   python code/mlp_classifier_epochs.py
   python code/cnn_pytorch.py
   ```

---

## 📊 Results (Approx.)
- **MLP (Basic)** → ~50% accuracy  
- **MLP (Epochs)** → ~48–50% accuracy  
- **CNN (PyTorch)** → ~77% accuracy  

---


---

## 🔍 Difference Between Code 1 and Code 2

Both `mlp_classifier_basic.py` and `mlp_classifier_epochs.py` use **MLPClassifier** from scikit-learn, but they differ in training approach:

| Feature              | Code 1 (Basic) | Code 2 (Epochs) |
|-----------------------|----------------|-----------------|
| Training method       | `fit` (all at once) | `partial_fit` (incremental, epoch by epoch) |
| Epoch control         | via `max_iter=500` | via custom loop (`for epoch in range(...)`) |
| Loss monitoring       | ❌ Not shown | ✅ Printed each epoch |
| Speed                 | Faster | Slower |
| Flexibility           | Less flexible | More flexible (can handle large/streaming data) |

In short: **Code 1 is simpler and faster**, while **Code 2 allows step-by-step monitoring of training progress (loss per epoch)**.


## 🛠 Technologies Used
- Python
- scikit-learn
- scikit-image
- PyTorch
- OpenCV
- NumPy, Matplotlib, Seaborn
