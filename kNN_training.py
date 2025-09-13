import os   #thu vien truy cap file
import cv2  #thu vien xu ly anh
import numpy as np  #thu vien toan hoc => xu ly mang du lieu
from sklearn.model_selection import train_test_split    #thu vien chia tap du lieu
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score #thu vien tinh toan cac chi so

#tien xu ly anh
def load_dataset(data_path, img_size = (32,32)):
    images = [] #luu du lieu anh
    labels = [] #luu nhan cua anh
    classes = ['cat', 'dog']

    for class_name in classes:
        class_path = os.path.join(data_path, class_name)    # duong dan den thu muc chua anh
        for img_file in os.listdir(class_path)[:2000]:  #gioi han 2000 anh/lop
            img_path = os.path.join(class_path, img_file)   # duong dan den thu muc anh
            #bo qua neu anh bi loi
            if not img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif')):
                continue
            img = cv2.imread(img_path)
            if img is None:
                print(f"Lỗi đọc ảnh: {img_path}")
                continue
            img = cv2.resize(img, img_size) # resize anh
            images.append(img.flatten()/255.0)  #chuyen doi anh thanh mang 1 chieu(flatten) va chuan hoa du lieu
            labels.append(0 if class_name == 'cat' else 1)
    return np.array(images), np.array(labels)

def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))  

class KNN:

    #khoi tao dtg
    def __init__(self, k=3):    # mac dinh k = 3 neu ko dc truyen tham so
        self.k = k  #thay doi gia tri k khi khoi tao dtg

    def fit(self, X, y):    #luu du lieu huan luyen
        self.X_train = X    #luu feature
        self.y_train = y    #luu nhan

    def predict(self, X):
        y_predict = []
        #duyet qua tung phan tu trong tap du lieu can du doan
        for x in X: 
            #tinh khoang cach giua x va tat ca cac phan tu trong tap du lieu huan luyen
            distances = [euclidean_distance(x, x_train) for x_train in self.X_train]
            #k diem gan nhat
            k_indices = np.argsort(distances)[:self.k]
            #lay nhan tu k diem gan nhat
            k_labels = self.y_train[k_indices]
            #bau chon nhan
            y_predict.append(np.bincount(k_labels).argmax())
        return np.array(y_predict)
    
X, y = load_dataset('C:\\Users\\Admin\\Desktop\\cats_and_dogs\\train')
#chia data set:
#lan 1: 80% train, 20 test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#lan 2: chia 80% train ban dau thanh 60% train va 20% test
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
#lay random 42 de dam bao chia data tai lap dc ket qua

#dung validation set de chon k
best_k =1
best_acc = 0
for k in [1, 3, 5, 7, 9, 11, 13, 15]:
    #k phai le tranh hoa
    knn = KNN(k=k)
    knn.fit(X_train, y_train)
    y_val_pred = knn.predict(X_val)
    acc = accuracy_score(y_val, y_val_pred)
    if acc > best_acc:
        best_acc = acc
        best_k = k

#training vs best_k
knn = KNN(k=best_k)
knn.fit(X_train, y_train)
y_predict = knn.predict(X_test)

#danh gia
print(f'Best k: {best_k}')
print(f'Accuracy: {accuracy_score(y_test, y_predict):.2f}')
print(f'Precision: {precision_score(y_test, y_predict):.2f}')
print(f'Recall: {recall_score(y_test, y_predict):.2f}')
print(f'F1 Score: {f1_score(y_test, y_predict):.2f}')