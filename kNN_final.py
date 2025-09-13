import os
import cv2
import numpy as np

def load_dataset(data_path, img_size=(32, 32)):
    images = []
    labels = []
    classes = ['cat', 'dog']

    for class_idx ,class_name in enumerate(['cat', 'dog']):
        class_path = os.path.join(data_path, class_name)
        for img_file in os.listdir(class_path)[:2000]:
            img = cv2.imread(os.path.join(class_path, img_file))
            if img is not None:
                img = cv2.resize(img, img_size).flatten() /255.0
                images.append(img)
                labels.append(class_idx)
    return np.array(images), np.array(labels)

def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))

class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        y_predict = []
        for x in X:
            distances = [euclidean_distance(x, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]
            y_predict.append(np.bincount(k_labels).argmax())
        return np.array(y_predict)

#xu ly anh rieng le
def preposs_image(image_path, img_size=(32, 32)):
    img = cv2.imread(image_path)
    if img is None: 
        raise Exception("Image not found")
    img = cv2.resize(img, img_size).flatten() / 255.0
    return img

#chay chinh chuong trinh
if __name__ == "__main__":
    data_path = 'C:\\Users\\Admin\\Desktop\\cats_and_dogs\\train'
    #load du lieu huan luyen
    X, y = load_dataset(data_path)
    image_path = input()    #duong dan den anh dau vao

    X, y = load_dataset(data_path)
    knn = KNN(k=11) #ket qua tu huan luyen
    knn.fit(X, y)

    img = preposs_image(image_path)
    prediction = knn.predict([img])[0]
    print("cat" if prediction == 0 else "dog")