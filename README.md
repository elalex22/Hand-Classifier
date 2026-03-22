# Image Classifier: K-Means + Neural Network (MLP)

Este proyecto implementa un sistema de clasificación de imágenes basado en la extracción de parches visuales y aprendizaje profundo.

## 🚀 Funcionamiento
El sistema sigue un enfoque híbrido:
1. **Feature Extraction**: Se extraen 50 "patches" aleatorios de 5x5 por imagen.
2. **Quantization**: Se utiliza **MiniBatchKMeans** para agrupar los parches en 81 centroides visuales.
3. **Classification**: Una red neuronal densa (Multilayer Perceptron) clasifica las imágenes basándose en la asignación de sus parches a los clústeres.

## 📋 Requisitos
Es necesario tener instalado Python 3.x y las siguientes librerías:
* OpenCV (`opencv-python`)
* NumPy
* Scikit-learn
* TensorFlow / Keras

## 📂 Estructura de Datos
El script asume una convención de nombres específica para las etiquetas: `img_label = filename[5:7]`.
Las carpetas de imágenes no se incluyen en el repositorio debido a su tamaño.

## 💻 Uso
Para ejecutar el entrenamiento y la prueba, usa el siguiente comando:
```bash
python final.py /ruta/a/entrenamiento /ruta/a/prueba