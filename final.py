
import cv2
import numpy as np
import os
from sklearn.feature_extraction import image
from sklearn.cluster import MiniBatchKMeans
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from keras.optimizers import SGD
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
import argparse

def total(dir1,dir2):
    dataset_path =dir1 # Cambiar por la carpeta en la que se encuentran las imágenes

    jpgFiles = [fJPG for fJPG in os.listdir(dataset_path) if fJPG.endswith('.jpg')]
    pSize = (5, 5)
    bufferData = []
    lista=[]

    # Extraer 50 patches aleatorios de cada imagen
    for filename in jpgFiles:
        img_path = os.path.join(dataset_path, filename)
        with open(img_path) as infile:
            # Obtener etiqueta
            img_label = filename[5:7] 
            lista.append(img_label)
            # Leer imagen
            img = cv2.imread(img_path)
            # Convertir imagen de BGR a RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Extraer patches  
            patches = image.extract_patches_2d(img_rgb, pSize, max_patches=50, random_state=0) # shape = (50,5,5,3)
            patches = np.reshape(patches, (len(patches), -1)) # shape = (50,75)
            bufferData.append(patches)
    dataIm = np.concatenate(bufferData, axis=0) # shape = (1000,75)  50 patches x 200 imágenes = 1000 patches
    dataIm = dataIm.astype(float)
    dataIm -= np.mean(dataIm, axis=0)
    dataIm /= np.std(dataIm, axis=0)

    # Aplicar algoritmo de k-means para agrupar los patches en 81 clusters
    kmeans = MiniBatchKMeans(n_clusters=81, random_state=0, verbose=True)
    kmeans.partial_fit(dataIm) 

    X = np.reshape(kmeans.labels_ , (len(jpgFiles),50))
    Y = np.array(lista)

    dataset_path1=dir2

    jpgFiles1 = [fJPG for fJPG in os.listdir(dataset_path1) if fJPG.endswith('.jpg')]
    bufferData1 = []
    for filename in jpgFiles1:
        img_path = os.path.join(dataset_path1, filename)
        with open(img_path) as infile:
            # Obtener etiqueta
            # Leer imagen
            img1 = cv2.imread(img_path)
            # Convertir imagen de BGR a RGB
            img_rgb1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
            # Extraer patches  
            patches1 = image.extract_patches_2d(img_rgb1, pSize, max_patches=50, random_state=0) # shape = (50,5,5,3)
            patches1 = np.reshape(patches1, (len(patches1), -1)) # shape = (50,75)
            bufferData1.append(patches1)
    dataIm1 = np.concatenate(bufferData1, axis=0) # shape = (1000,75)  50 patches x 200 imágenes = 1000 patches
    dataIm1 = dataIm1.astype(float)
    dataIm1 -= np.mean(dataIm1, axis=0)
    dataIm1 /= np.std(dataIm1, axis=0)
    kmeans1 = MiniBatchKMeans(n_clusters=81, random_state=0, verbose=True)
    kmeans1.partial_fit(dataIm1) 
    X_test = np.reshape(kmeans1.labels_ , (len(jpgFiles1),50))


    num_classes = 4  
    hidden_layers = 2
    hidden_dimensions = 128
    learning_rate = 0.0005
    batch_size = 128
    epochs = 50
    patience = 10
    label_encoder = LabelEncoder()
    y_encoded=label_encoder.fit_transform(Y)
    y_final = to_categorical(y_encoded, num_classes)
    traduc=list(label_encoder.classes_)

    model = Sequential()
    model.add(Input((X.shape[1],)))
    for _ in range(hidden_layers):
        model.add(Dense(hidden_dimensions, activation='relu', kernel_regularizer='l2'))
        model.add(Dropout(0.3))  
    model.add(Dense(num_classes, activation='softmax'))

    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)

    history = model.fit(
        X, y_final,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )
    predictions=model.predict(X_test)
    predicted_classes = np.argmax(predictions, axis=1)
    predicted_classes_dict = {}

    # Iterar sobre los archivos de imagen y sus correspondientes clases predichas
    for i, filename in enumerate(jpgFiles1):
        # Asociar el nombre de archivo con la clase predicha
        predicted_classes_dict[filename[:4]] = traduc[predicted_classes[i]]
    for key, value in predicted_classes_dict.items():
        print({key}, {value})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clasificador de imágenes con K-means y red neuronal.")
    parser.add_argument("dir_train", help="Directorio de imágenes de entrenamiento")
    parser.add_argument("dir_test", help="Directorio de imágenes de prueba")

    args = parser.parse_args()
    total(args.dir_train, args.dir_test)