import numpy as np  # numerical computation
import os  # file path
from skimage.io import imread  # load and changing images
from skimage.transform import resize
from sklearn.neural_network import MLPClassifier  # create MLP
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt  # draw diagram
import time

# Start the timer
start_time = time.time()

# folders path
base_dir = os.path.abspath(os.path.dirname(__file__))
train_dir = os.path.join(base_dir, 'Traffic sign dataset', '2')
test_dir = os.path.join(base_dir, 'Traffic sign dataset', '1')

# loading images and extract labels
def load_data_with_labels(directory):
    images = []
    labels = []
    for image_name in os.listdir(directory):
            image_path = os.path.join(directory, image_name)
            image = imread(image_path)
            image_resized = resize(image, (75, 75))
            images.append(image_resized)
            label = int(image_name[:3])  # consider first 3 number of file names as label
            labels.append(label)
    print(f'Loaded {len(images)} images from {directory}')
    return np.array(images), np.array(labels)

# loading data
train_images, train_labels = load_data_with_labels(train_dir)
test_images, test_labels = load_data_with_labels(test_dir)

# checking the number of uploaded images
if train_images.size == 0 or test_images.size == 0:
    print("Error: No images loaded. Please check the dataset directory paths and structure.")
else:
    # changing the data to vectors for MLPClassifier
    train_images = train_images.reshape(train_images.shape[0], -1)
    test_images = test_images.reshape(test_images.shape[0], -1)

    # epoch and learning rate
    model = MLPClassifier(hidden_layer_sizes=(512, 256, 128), activation='relu', solver='adam', learning_rate_init=0.001, max_iter=1)

    # training model
    num_epochs = 30
    for epoch in range(num_epochs):
        model.partial_fit(train_images, train_labels, classes=np.unique(train_labels))
        loss = model.loss_
        print(f"Epoch {epoch + 1}, Loss: {loss}")

    # prediction on training data
    predicted_labels = model.predict(test_images)

    # End the timer
    end_time = time.time()

    # Calculate the running time
    running_time = end_time - start_time
    print(f"Running time: {running_time} seconds")
 
    # accuracy
    accuracy = accuracy_score(test_labels, predicted_labels) * 100
    print(f'Accuracy score: {accuracy:.2f}%')

    # confusion matrix
    conf_matrix = confusion_matrix(test_labels, predicted_labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()
 
