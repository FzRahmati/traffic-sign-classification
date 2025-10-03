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
 
'''
Epoch 1, Loss: 5.629372452219763
Epoch 2, Loss: 2.9615161618492674
Epoch 3, Loss: 2.378766821569688
Epoch 4, Loss: 1.9740719279229628
Epoch 5, Loss: 1.6331930057553445
Epoch 6, Loss: 1.309423790301565
Epoch 7, Loss: 1.090475737292196
Epoch 8, Loss: 0.8987469326758343
Epoch 9, Loss: 0.8121196906323846
Epoch 10, Loss: 0.6568430397212505
Epoch 11, Loss: 0.5407889990957011
Epoch 12, Loss: 0.48232352947628593
Epoch 13, Loss: 0.4096066577963883
Epoch 14, Loss: 0.35792154027840667
Epoch 15, Loss: 0.33238587650518986
Epoch 16, Loss: 0.31964110476679114
Epoch 17, Loss: 0.26597958209027056
Epoch 18, Loss: 0.2306648169257087
Epoch 19, Loss: 0.18595654333159353
Epoch 20, Loss: 0.16462539806804574
Epoch 21, Loss: 0.13593528021416504
Epoch 22, Loss: 0.13591370446290238
Epoch 23, Loss: 0.13107512281155742
Epoch 24, Loss: 0.12762263655223344
Epoch 25, Loss: 0.0971191256132942
Epoch 26, Loss: 0.07960704636047311
Epoch 27, Loss: 0.07409309389764927
Epoch 28, Loss: 0.06926210520502202
Epoch 29, Loss: 0.06738823092528885
Epoch 30, Loss: 0.054892833863469895
Running time: 372.60140562057495 seconds
Accuracy score: 50.45%
 '''   
'''

Epoch 1, Loss: 6.566449139966262
Epoch 2, Loss: 3.2667460628446356
Epoch 3, Loss: 2.6865561042982247
Epoch 4, Loss: 2.200935647726505
Epoch 5, Loss: 1.8900079231746654
Epoch 6, Loss: 1.5967359164138377
Epoch 7, Loss: 1.3823748047655482
Epoch 8, Loss: 1.1326268924938818
Epoch 9, Loss: 0.9886086871518616
Epoch 10, Loss: 0.8269728990834359
Epoch 11, Loss: 0.7071180280537406
Epoch 12, Loss: 0.6277396890792519
Epoch 13, Loss: 0.5362697141315114
Epoch 14, Loss: 0.48997574990703946
Epoch 15, Loss: 0.42754436068486806
Epoch 16, Loss: 0.40234292582374065
Epoch 17, Loss: 0.36300530068926806
Epoch 18, Loss: 0.30867617814749504
Epoch 19, Loss: 0.24964109287521616
Epoch 20, Loss: 0.24339583232657777
Epoch 21, Loss: 0.2159559338645669
Epoch 22, Loss: 0.17934627793961544
Epoch 23, Loss: 0.14939688987291724
Epoch 24, Loss: 0.13848989158552835
Epoch 25, Loss: 0.17170728018120313
Epoch 26, Loss: 0.17719429901483794
Epoch 27, Loss: 0.18664997312701243
Epoch 28, Loss: 0.1556640926088557
Running time: 358.0518755912781 seconds
Accuracy score: 48.10%
'''