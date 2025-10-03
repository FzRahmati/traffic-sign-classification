import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Start the timer
start_time = time.time()

base_dir = os.path.abspath(os.path.dirname(__file__))
train_dir = os.path.join(base_dir, 'Traffic sign dataset', '2')
test_dir = os.path.join(base_dir, 'Traffic sign dataset', '1')

# Define function to load images and labels
def load_data_with_labels(directory):
    images = []
    labels = []
    for image_name in os.listdir(directory):
        image_path = os.path.join(directory, image_name)
        image = cv2.imread(image_path)
        image_resized = cv2.resize(image, (75, 75))
        images.append(image_resized)
        label = int(image_name[:3]) # Consider first 3 characters of file name as label
        labels.append(label)
    print(f"Loaded {len(images)} images from {directory}")
    return np.array(images), np.array(labels)

# Load training and testing data
X_train, Y_train = load_data_with_labels(train_dir)
X_test, Y_test = load_data_with_labels(test_dir)

# Check number of loaded images
if X_train.size == 0 or X_test.size == 0:
    print("Error: No images loaded. Please check the dataset directory paths and structure.")
else:
    print(f"Loaded {len(X_train)} training images and {len(X_test)} testing images")

# Preprocess the data
X_train, X_test = X_train / 255.0, X_test / 255.0
Y_train, Y_test = torch.from_numpy(Y_train).long(), torch.from_numpy(Y_test).long()

# Create TensorDatasets
train_data = TensorDataset(torch.from_numpy(X_train).float(), Y_train)
test_data = TensorDataset(torch.from_numpy(X_test).float(), Y_test)

# Create DataLoaders
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# CNN Model definition with PyTorch
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=5, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 58)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.reshape(-1, 128 * 8 * 8)
        x = torch.relu(self.fc1(x))   #512 neurons
        x = self.dropout(x)
        x = self.fc2(x)     #58 classes
        return x

# Model instantiation
model = CNN()

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train the model
num_epochs = 28
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images.permute(0, 3, 1, 2))
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch + 1}, Loss: {running_loss / len(train_loader)}")

# End the timer
end_time = time.time()

# Calculate the running time
running_time = end_time - start_time
print(f"Running time: {running_time} seconds")

# Evaluate the model
Y_pred = []
Y_true = []

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.permute(0, 3, 1, 2))
        _, predicted = torch.max(outputs, 1)
        Y_pred.extend(predicted.cpu().numpy())
        Y_true.extend(labels.cpu().numpy())

accuracy = accuracy_score(Y_true, Y_pred)
print("Accuracy:", accuracy*100)

# Confusion Matrix
conf_matrix = confusion_matrix(Y_true, Y_pred)
plt.figure(figsize=(12, 9))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

'''
Loaded 4170 training images and 2002 testing images
Epoch 1, Loss: 3.099648704965606
Epoch 2, Loss: 1.2027994121303995
Epoch 3, Loss: 0.43459559089809885
Epoch 4, Loss: 0.18370233592044077
Epoch 5, Loss: 0.10373583814001043
Epoch 6, Loss: 0.07663813860018788
Epoch 7, Loss: 0.0591652880102247
Epoch 8, Loss: 0.03587026349878701
Epoch 9, Loss: 0.037112363250455145
Epoch 10, Loss: 0.019948585715916012
Epoch 11, Loss: 0.029843649532378676
Epoch 12, Loss: 0.01700974127268512
Epoch 13, Loss: 0.009603353851564633
Epoch 14, Loss: 0.03656315788031709
Epoch 15, Loss: 0.03920420689829572
Epoch 16, Loss: 0.023733391874447157
Epoch 17, Loss: 0.04644065209365479
Epoch 18, Loss: 0.029120102076980514
Epoch 19, Loss: 0.016171840684816
Epoch 20, Loss: 0.009557364245766337
Epoch 21, Loss: 0.025407566448777067
Epoch 22, Loss: 0.021968109351243187
Epoch 23, Loss: 0.008078034685337908
Epoch 24, Loss: 0.01360407223768345
Epoch 25, Loss: 0.017622090147252658
Epoch 26, Loss: 0.03643933498842532
Epoch 27, Loss: 0.006881232081305457
Epoch 28, Loss: 0.00096989089908267
Running time: 2066.291736841202 seconds
Accuracy: 77.52247752247752
'''