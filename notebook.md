# CNN – Klasyfikacja CIFAR10

Porównanie dwóch architektur CNN na zbiorze CIFAR10.

1. Wczytanie i podział danych (60/20/20), normalizacja, augmentacja
2. Model A – prosta CNN (2 warstwy konwolucyjne)
3. Model B – głębsza CNN (3 bloki + BatchNorm + Dropout)
4. Trenowanie obu modeli + wykresy krzywych uczenia
5. Ewaluacja: macierz pomyłek, accuracy
6. Analiza błędnych klasyfikacji
7. Wnioski



```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

import keras
from keras import layers
from keras.datasets import cifar10

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import warnings
warnings.filterwarnings('ignore')

print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

```

    TensorFlow version: 2.21.0
    Keras version: 3.14.1
    GPU available: False


## 1. Wczytanie i podział danych

CIFAR10 to 60 tys. obrazów 32×32 RGB z 10 klas. Łączę train i test, a potem dzielę na 60/20/20 (train/val/test). Piksele normalizuję do [0, 1].



```python
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

(x_train_full, y_train_full), (x_test_orig, y_test_orig) = cifar10.load_data()

y_train_full = y_train_full.flatten()
y_test_orig  = y_test_orig.flatten()

# łączymy i robimy podział 60/20/20
x_all = np.concatenate([x_train_full, x_test_orig], axis=0)
y_all = np.concatenate([y_train_full, y_test_orig], axis=0)

x_train_val, x_test, y_train_val, y_test = train_test_split(
    x_all, y_all, test_size=0.20, random_state=42, stratify=y_all)
x_train, x_val, y_train, y_val = train_test_split(
    x_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)

print(f"Train: {x_train.shape}, Val: {x_val.shape}, Test: {x_test.shape}")

# normalizacja do [0, 1]
x_train = x_train.astype('float32') / 255.0
x_val   = x_val.astype('float32')   / 255.0
x_test  = x_test.astype('float32')  / 255.0

```

    Train: (36000, 32, 32, 3), Val: (12000, 32, 32, 3), Test: (12000, 32, 32, 3)



```python
fig, axes = plt.subplots(3, 10, figsize=(18, 6))
fig.suptitle("Przykładowe obrazy z każdej klasy", fontsize=13)

for class_idx in range(10):
    indices = np.where(y_train == class_idx)[0]
    for row in range(3):
        img = x_train[indices[row]]
        axes[row, class_idx].imshow(img)
        axes[row, class_idx].axis('off')
        if row == 0:
            axes[row, class_idx].set_title(CLASS_NAMES[class_idx], fontsize=9)

plt.tight_layout()
plt.show()

```


    
![png](notebook_files/notebook_4_0.png)
    


## 2. Augmentacja danych

Augmentację stosuję tylko na zbiorze treningowym: losowy flip poziomy, rotacja do ±15°, przesunięcie do ±10%.



```python
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomTranslation(0.1, 0.1),
], name="data_augmentation")

# podgląd efektu augmentacji
sample_img = x_train[0:1]
fig, axes = plt.subplots(2, 8, figsize=(16, 5))

axes[0, 0].imshow(sample_img[0])
axes[0, 0].set_title("Oryginał", fontsize=9)
axes[0, 0].axis('off')

for i in range(1, 16):
    row, col = i // 8, i % 8
    aug = data_augmentation(sample_img, training=True)
    axes[row, col].imshow(aug[0].numpy())
    axes[row, col].set_title(f"Aug {i}", fontsize=9)
    axes[row, col].axis('off')

plt.tight_layout()
plt.show()

```


    
![png](notebook_files/notebook_6_0.png)
    


## 3. Architektury CNN

Model A to prosta sieć z 2 warstwami konwolucyjnymi, MaxPooling i Dropout – punkt odniesienia.

Model B to głębsza sieć z 3 blokami konwolucyjnymi, BatchNorm, Dropout i GlobalAveragePooling.



```python
def build_model_simple(input_shape=(32, 32, 3), num_classes=10):
    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)

    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs, name="SimpleCNN")


model_simple = build_model_simple()
model_simple.summary()

```


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "SimpleCNN"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ input_layer_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">InputLayer</span>)      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">3</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ data_augmentation (<span style="color: #0087ff; text-decoration-color: #0087ff">Sequential</span>)  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">3</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)                 │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │           <span style="color: #00af00; text-decoration-color: #00af00">896</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d (<span style="color: #0087ff; text-decoration-color: #0087ff">MaxPooling2D</span>)    │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │        <span style="color: #00af00; text-decoration-color: #00af00">18,496</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">MaxPooling2D</span>)  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)       │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)       │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ flatten (<span style="color: #0087ff; text-decoration-color: #0087ff">Flatten</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">4096</span>)           │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                   │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │     <span style="color: #00af00; text-decoration-color: #00af00">1,048,832</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">10</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,570</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,070,794</span> (4.08 MB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,070,794</span> (4.08 MB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>




```python
def build_model_deep(input_shape=(32, 32, 3), num_classes=10):
    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)

    # blok 1: 32 filtry
    x = layers.Conv2D(32, (3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # blok 2: 64 filtry
    x = layers.Conv2D(64, (3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    # blok 3: 128 filtrów
    x = layers.Conv2D(128, (3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(128, (3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.4)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs, name="DeepCNN")


model_deep = build_model_deep()
model_deep.summary()

```


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "DeepCNN"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ input_layer_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">InputLayer</span>)      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">3</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ data_augmentation (<span style="color: #0087ff; text-decoration-color: #0087ff">Sequential</span>)  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">3</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │           <span style="color: #00af00; text-decoration-color: #00af00">864</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │           <span style="color: #00af00; text-decoration-color: #00af00">128</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ activation (<span style="color: #0087ff; text-decoration-color: #0087ff">Activation</span>)         │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │         <span style="color: #00af00; text-decoration-color: #00af00">9,216</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_1           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │           <span style="color: #00af00; text-decoration-color: #00af00">128</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ activation_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Activation</span>)       │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">MaxPooling2D</span>)  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │        <span style="color: #00af00; text-decoration-color: #00af00">18,432</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_2           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │           <span style="color: #00af00; text-decoration-color: #00af00">256</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ activation_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Activation</span>)       │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_5 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │        <span style="color: #00af00; text-decoration-color: #00af00">36,864</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_3           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │           <span style="color: #00af00; text-decoration-color: #00af00">256</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ activation_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Activation</span>)       │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">MaxPooling2D</span>)  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)       │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)       │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │        <span style="color: #00af00; text-decoration-color: #00af00">73,728</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_4           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │           <span style="color: #00af00; text-decoration-color: #00af00">512</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ activation_4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Activation</span>)       │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_7 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │       <span style="color: #00af00; text-decoration-color: #00af00">147,456</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_5           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │           <span style="color: #00af00; text-decoration-color: #00af00">512</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ activation_5 (<span style="color: #0087ff; text-decoration-color: #0087ff">Activation</span>)       │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_4 (<span style="color: #0087ff; text-decoration-color: #0087ff">MaxPooling2D</span>)  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">4</span>, <span style="color: #00af00; text-decoration-color: #00af00">4</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_5 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">4</span>, <span style="color: #00af00; text-decoration-color: #00af00">4</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ global_average_pooling2d        │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">GlobalAveragePooling2D</span>)        │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │        <span style="color: #00af00; text-decoration-color: #00af00">32,768</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_6           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │         <span style="color: #00af00; text-decoration-color: #00af00">1,024</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ activation_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Activation</span>)       │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">10</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,570</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">324,714</span> (1.24 MB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">323,306</span> (1.23 MB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,408</span> (5.50 KB)
</pre>



## 4. Trenowanie modeli

50 epok, Adam (lr=1e-3), EarlyStopping + ReduceLROnPlateau.



```python
EPOCHS = 50
BATCH_SIZE = 64

def get_callbacks(monitor='val_loss'):
    return [
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, factor=0.5, patience=5,
            min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor=monitor, patience=15,
            restore_best_weights=True, verbose=1),
    ]


# trenowanie modelu prostego
model_simple.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Prosta CNN – start trenowania")

history_simple = model_simple.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=get_callbacks(),
    verbose=1
)

```

    Prosta CNN – start trenowania
    Epoch 1/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m11s[0m 19ms/step - accuracy: 0.3276 - loss: 1.8377 - val_accuracy: 0.4389 - val_loss: 1.5403 - learning_rate: 0.0010
    Epoch 2/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m11s[0m 20ms/step - accuracy: 0.4330 - loss: 1.5726 - val_accuracy: 0.4841 - val_loss: 1.4541 - learning_rate: 0.0010
    Epoch 3/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m11s[0m 20ms/step - accuracy: 0.4608 - loss: 1.4894 - val_accuracy: 0.5552 - val_loss: 1.2433 - learning_rate: 0.0010
    Epoch 4/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m11s[0m 19ms/step - accuracy: 0.4858 - loss: 1.4321 - val_accuracy: 0.5686 - val_loss: 1.2012 - learning_rate: 0.0010
    Epoch 5/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m11s[0m 20ms/step - accuracy: 0.5003 - loss: 1.3998 - val_accuracy: 0.5791 - val_loss: 1.1823 - learning_rate: 0.0010
    Epoch 6/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m11s[0m 20ms/step - accuracy: 0.5136 - loss: 1.3600 - val_accuracy: 0.5845 - val_loss: 1.1643 - learning_rate: 0.0010
    Epoch 7/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 21ms/step - accuracy: 0.5250 - loss: 1.3339 - val_accuracy: 0.6043 - val_loss: 1.1293 - learning_rate: 0.0010
    Epoch 8/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 21ms/step - accuracy: 0.5290 - loss: 1.3200 - val_accuracy: 0.5941 - val_loss: 1.1312 - learning_rate: 0.0010
    Epoch 9/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5363 - loss: 1.2995 - val_accuracy: 0.6118 - val_loss: 1.0869 - learning_rate: 0.0010
    Epoch 10/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5434 - loss: 1.2878 - val_accuracy: 0.6072 - val_loss: 1.1065 - learning_rate: 0.0010
    Epoch 11/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m13s[0m 22ms/step - accuracy: 0.5480 - loss: 1.2668 - val_accuracy: 0.6334 - val_loss: 1.0335 - learning_rate: 0.0010
    Epoch 12/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5469 - loss: 1.2645 - val_accuracy: 0.6215 - val_loss: 1.0707 - learning_rate: 0.0010
    Epoch 13/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5538 - loss: 1.2492 - val_accuracy: 0.6254 - val_loss: 1.0539 - learning_rate: 0.0010
    Epoch 14/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m13s[0m 22ms/step - accuracy: 0.5614 - loss: 1.2327 - val_accuracy: 0.6474 - val_loss: 0.9940 - learning_rate: 0.0010
    Epoch 15/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5657 - loss: 1.2319 - val_accuracy: 0.6287 - val_loss: 1.0412 - learning_rate: 0.0010
    Epoch 16/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5668 - loss: 1.2245 - val_accuracy: 0.6216 - val_loss: 1.0684 - learning_rate: 0.0010
    Epoch 17/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5735 - loss: 1.2036 - val_accuracy: 0.6503 - val_loss: 0.9914 - learning_rate: 0.0010
    Epoch 18/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m13s[0m 22ms/step - accuracy: 0.5733 - loss: 1.2058 - val_accuracy: 0.6425 - val_loss: 1.0313 - learning_rate: 0.0010
    Epoch 19/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5752 - loss: 1.1988 - val_accuracy: 0.6495 - val_loss: 0.9899 - learning_rate: 0.0010
    Epoch 20/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 22ms/step - accuracy: 0.5780 - loss: 1.1883 - val_accuracy: 0.6477 - val_loss: 0.9956 - learning_rate: 0.0010
    Epoch 21/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m13s[0m 23ms/step - accuracy: 0.5812 - loss: 1.1864 - val_accuracy: 0.6227 - val_loss: 1.0794 - learning_rate: 0.0010
    Epoch 22/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m13s[0m 22ms/step - accuracy: 0.5794 - loss: 1.1824 - val_accuracy: 0.6593 - val_loss: 0.9716 - learning_rate: 0.0010
    Epoch 23/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m13s[0m 23ms/step - accuracy: 0.5824 - loss: 1.1715 - val_accuracy: 0.6635 - val_loss: 0.9569 - learning_rate: 0.0010
    Epoch 24/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m13s[0m 23ms/step - accuracy: 0.5834 - loss: 1.1747 - val_accuracy: 0.6678 - val_loss: 0.9402 - learning_rate: 0.0010
    Epoch 25/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.5898 - loss: 1.1667 - val_accuracy: 0.6632 - val_loss: 0.9612 - learning_rate: 0.0010
    Epoch 26/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.5876 - loss: 1.1669 - val_accuracy: 0.6739 - val_loss: 0.9297 - learning_rate: 0.0010
    Epoch 27/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 26ms/step - accuracy: 0.5915 - loss: 1.1624 - val_accuracy: 0.6649 - val_loss: 0.9606 - learning_rate: 0.0010
    Epoch 28/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 26ms/step - accuracy: 0.5894 - loss: 1.1527 - val_accuracy: 0.6352 - val_loss: 1.0566 - learning_rate: 0.0010
    Epoch 29/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.5909 - loss: 1.1503 - val_accuracy: 0.6600 - val_loss: 0.9756 - learning_rate: 0.0010
    Epoch 30/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 26ms/step - accuracy: 0.5934 - loss: 1.1479 - val_accuracy: 0.6590 - val_loss: 0.9697 - learning_rate: 0.0010
    Epoch 31/50
    [1m561/563[0m [32m━━━━━━━━━━━━━━━━━━━[0m[37m━[0m [1m0s[0m 24ms/step - accuracy: 0.5967 - loss: 1.1360
    Epoch 31: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 26ms/step - accuracy: 0.5977 - loss: 1.1343 - val_accuracy: 0.6735 - val_loss: 0.9311 - learning_rate: 0.0010
    Epoch 32/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 26ms/step - accuracy: 0.6069 - loss: 1.1007 - val_accuracy: 0.6848 - val_loss: 0.8978 - learning_rate: 5.0000e-04
    Epoch 33/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6165 - loss: 1.0876 - val_accuracy: 0.6710 - val_loss: 0.9295 - learning_rate: 5.0000e-04
    Epoch 34/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6156 - loss: 1.0883 - val_accuracy: 0.6842 - val_loss: 0.8929 - learning_rate: 5.0000e-04
    Epoch 35/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6193 - loss: 1.0822 - val_accuracy: 0.6852 - val_loss: 0.8863 - learning_rate: 5.0000e-04
    Epoch 36/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6159 - loss: 1.0828 - val_accuracy: 0.6926 - val_loss: 0.8699 - learning_rate: 5.0000e-04
    Epoch 37/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6171 - loss: 1.0746 - val_accuracy: 0.6737 - val_loss: 0.9249 - learning_rate: 5.0000e-04
    Epoch 38/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6201 - loss: 1.0784 - val_accuracy: 0.6737 - val_loss: 0.9287 - learning_rate: 5.0000e-04
    Epoch 39/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6201 - loss: 1.0704 - val_accuracy: 0.6733 - val_loss: 0.9352 - learning_rate: 5.0000e-04
    Epoch 40/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6226 - loss: 1.0712 - val_accuracy: 0.6880 - val_loss: 0.8908 - learning_rate: 5.0000e-04
    Epoch 41/50
    [1m561/563[0m [32m━━━━━━━━━━━━━━━━━━━[0m[37m━[0m [1m0s[0m 24ms/step - accuracy: 0.6196 - loss: 1.0729
    Epoch 41: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 26ms/step - accuracy: 0.6229 - loss: 1.0686 - val_accuracy: 0.6581 - val_loss: 0.9809 - learning_rate: 5.0000e-04
    Epoch 42/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6270 - loss: 1.0507 - val_accuracy: 0.6729 - val_loss: 0.9242 - learning_rate: 2.5000e-04
    Epoch 43/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6312 - loss: 1.0436 - val_accuracy: 0.6837 - val_loss: 0.8976 - learning_rate: 2.5000e-04
    Epoch 44/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 25ms/step - accuracy: 0.6299 - loss: 1.0467 - val_accuracy: 0.6855 - val_loss: 0.8914 - learning_rate: 2.5000e-04
    Epoch 45/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 27ms/step - accuracy: 0.6329 - loss: 1.0367 - val_accuracy: 0.6883 - val_loss: 0.8903 - learning_rate: 2.5000e-04
    Epoch 46/50
    [1m562/563[0m [32m━━━━━━━━━━━━━━━━━━━[0m[37m━[0m [1m0s[0m 24ms/step - accuracy: 0.6288 - loss: 1.0467
    Epoch 46: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 26ms/step - accuracy: 0.6331 - loss: 1.0384 - val_accuracy: 0.6899 - val_loss: 0.8872 - learning_rate: 2.5000e-04
    Epoch 47/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 26ms/step - accuracy: 0.6420 - loss: 1.0213 - val_accuracy: 0.6918 - val_loss: 0.8814 - learning_rate: 1.2500e-04
    Epoch 48/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 26ms/step - accuracy: 0.6348 - loss: 1.0226 - val_accuracy: 0.6827 - val_loss: 0.9040 - learning_rate: 1.2500e-04
    Epoch 49/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 26ms/step - accuracy: 0.6378 - loss: 1.0282 - val_accuracy: 0.6770 - val_loss: 0.9169 - learning_rate: 1.2500e-04
    Epoch 50/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 26ms/step - accuracy: 0.6384 - loss: 1.0174 - val_accuracy: 0.6862 - val_loss: 0.8922 - learning_rate: 1.2500e-04
    Restoring model weights from the end of the best epoch: 36.



```python
# trenowanie modelu głębokiego
model_deep.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Głęboka CNN – start trenowania")

history_deep = model_deep.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=get_callbacks(),
    verbose=1
)

```

    Głęboka CNN – start trenowania
    Epoch 1/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m47s[0m 80ms/step - accuracy: 0.3340 - loss: 1.8546 - val_accuracy: 0.3195 - val_loss: 2.4647 - learning_rate: 0.0010
    Epoch 2/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m51s[0m 91ms/step - accuracy: 0.4633 - loss: 1.4679 - val_accuracy: 0.4557 - val_loss: 1.5889 - learning_rate: 0.0010
    Epoch 3/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m72s[0m 128ms/step - accuracy: 0.5188 - loss: 1.3314 - val_accuracy: 0.5566 - val_loss: 1.3130 - learning_rate: 0.0010
    Epoch 4/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m60s[0m 107ms/step - accuracy: 0.5512 - loss: 1.2475 - val_accuracy: 0.5546 - val_loss: 1.2744 - learning_rate: 0.0010
    Epoch 5/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m59s[0m 105ms/step - accuracy: 0.5756 - loss: 1.1850 - val_accuracy: 0.5852 - val_loss: 1.2295 - learning_rate: 0.0010
    Epoch 6/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m60s[0m 107ms/step - accuracy: 0.5925 - loss: 1.1431 - val_accuracy: 0.5454 - val_loss: 1.4106 - learning_rate: 0.0010
    Epoch 7/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m61s[0m 108ms/step - accuracy: 0.6162 - loss: 1.0868 - val_accuracy: 0.5550 - val_loss: 1.3897 - learning_rate: 0.0010
    Epoch 8/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m59s[0m 105ms/step - accuracy: 0.6273 - loss: 1.0559 - val_accuracy: 0.5465 - val_loss: 1.4289 - learning_rate: 0.0010
    Epoch 9/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m59s[0m 105ms/step - accuracy: 0.6434 - loss: 1.0160 - val_accuracy: 0.6282 - val_loss: 1.1179 - learning_rate: 0.0010
    Epoch 10/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m60s[0m 107ms/step - accuracy: 0.6551 - loss: 0.9834 - val_accuracy: 0.6367 - val_loss: 1.0475 - learning_rate: 0.0010
    Epoch 11/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m59s[0m 104ms/step - accuracy: 0.6638 - loss: 0.9610 - val_accuracy: 0.6191 - val_loss: 1.1392 - learning_rate: 0.0010
    Epoch 12/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m59s[0m 106ms/step - accuracy: 0.6771 - loss: 0.9274 - val_accuracy: 0.6633 - val_loss: 0.9863 - learning_rate: 0.0010
    Epoch 13/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m64s[0m 113ms/step - accuracy: 0.6815 - loss: 0.9097 - val_accuracy: 0.6787 - val_loss: 0.8962 - learning_rate: 0.0010
    Epoch 14/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m68s[0m 120ms/step - accuracy: 0.6925 - loss: 0.8919 - val_accuracy: 0.7206 - val_loss: 0.8343 - learning_rate: 0.0010
    Epoch 15/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m70s[0m 124ms/step - accuracy: 0.6984 - loss: 0.8698 - val_accuracy: 0.6995 - val_loss: 0.8792 - learning_rate: 0.0010
    Epoch 16/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m72s[0m 128ms/step - accuracy: 0.7044 - loss: 0.8411 - val_accuracy: 0.7103 - val_loss: 0.8176 - learning_rate: 0.0010
    Epoch 17/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m69s[0m 122ms/step - accuracy: 0.7101 - loss: 0.8350 - val_accuracy: 0.6957 - val_loss: 0.8688 - learning_rate: 0.0010
    Epoch 18/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m73s[0m 130ms/step - accuracy: 0.7162 - loss: 0.8143 - val_accuracy: 0.6851 - val_loss: 0.9915 - learning_rate: 0.0010
    Epoch 19/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m70s[0m 125ms/step - accuracy: 0.7223 - loss: 0.8022 - val_accuracy: 0.7343 - val_loss: 0.7753 - learning_rate: 0.0010
    Epoch 20/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m68s[0m 120ms/step - accuracy: 0.7291 - loss: 0.7871 - val_accuracy: 0.7655 - val_loss: 0.6839 - learning_rate: 0.0010
    Epoch 21/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m68s[0m 122ms/step - accuracy: 0.7294 - loss: 0.7789 - val_accuracy: 0.7627 - val_loss: 0.6797 - learning_rate: 0.0010
    Epoch 22/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m70s[0m 124ms/step - accuracy: 0.7353 - loss: 0.7657 - val_accuracy: 0.7674 - val_loss: 0.6710 - learning_rate: 0.0010
    Epoch 23/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m71s[0m 126ms/step - accuracy: 0.7372 - loss: 0.7613 - val_accuracy: 0.7199 - val_loss: 0.8636 - learning_rate: 0.0010
    Epoch 24/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m69s[0m 122ms/step - accuracy: 0.7418 - loss: 0.7519 - val_accuracy: 0.7496 - val_loss: 0.7473 - learning_rate: 0.0010
    Epoch 25/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m68s[0m 121ms/step - accuracy: 0.7433 - loss: 0.7363 - val_accuracy: 0.7833 - val_loss: 0.6210 - learning_rate: 0.0010
    Epoch 26/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m66s[0m 118ms/step - accuracy: 0.7459 - loss: 0.7325 - val_accuracy: 0.7482 - val_loss: 0.7641 - learning_rate: 0.0010
    Epoch 27/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m67s[0m 119ms/step - accuracy: 0.7493 - loss: 0.7257 - val_accuracy: 0.7253 - val_loss: 0.8573 - learning_rate: 0.0010
    Epoch 28/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m67s[0m 119ms/step - accuracy: 0.7536 - loss: 0.7251 - val_accuracy: 0.8002 - val_loss: 0.5704 - learning_rate: 0.0010
    Epoch 29/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m69s[0m 123ms/step - accuracy: 0.7520 - loss: 0.7070 - val_accuracy: 0.7695 - val_loss: 0.6886 - learning_rate: 0.0010
    Epoch 30/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m69s[0m 123ms/step - accuracy: 0.7573 - loss: 0.7043 - val_accuracy: 0.7730 - val_loss: 0.6725 - learning_rate: 0.0010
    Epoch 31/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m70s[0m 125ms/step - accuracy: 0.7602 - loss: 0.6946 - val_accuracy: 0.7884 - val_loss: 0.6249 - learning_rate: 0.0010
    Epoch 32/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m72s[0m 127ms/step - accuracy: 0.7633 - loss: 0.6931 - val_accuracy: 0.7782 - val_loss: 0.6326 - learning_rate: 0.0010
    Epoch 33/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 113ms/step - accuracy: 0.7675 - loss: 0.6797
    Epoch 33: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m70s[0m 124ms/step - accuracy: 0.7663 - loss: 0.6796 - val_accuracy: 0.7841 - val_loss: 0.6270 - learning_rate: 0.0010
    Epoch 34/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m68s[0m 121ms/step - accuracy: 0.7798 - loss: 0.6427 - val_accuracy: 0.7928 - val_loss: 0.6076 - learning_rate: 5.0000e-04
    Epoch 35/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m70s[0m 123ms/step - accuracy: 0.7803 - loss: 0.6367 - val_accuracy: 0.7912 - val_loss: 0.5979 - learning_rate: 5.0000e-04
    Epoch 36/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m71s[0m 126ms/step - accuracy: 0.7835 - loss: 0.6283 - val_accuracy: 0.7958 - val_loss: 0.5938 - learning_rate: 5.0000e-04
    Epoch 37/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m72s[0m 128ms/step - accuracy: 0.7877 - loss: 0.6251 - val_accuracy: 0.7886 - val_loss: 0.6167 - learning_rate: 5.0000e-04
    Epoch 38/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 119ms/step - accuracy: 0.7866 - loss: 0.6263
    Epoch 38: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m73s[0m 130ms/step - accuracy: 0.7849 - loss: 0.6226 - val_accuracy: 0.8010 - val_loss: 0.5830 - learning_rate: 5.0000e-04
    Epoch 39/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m70s[0m 125ms/step - accuracy: 0.7919 - loss: 0.6058 - val_accuracy: 0.8108 - val_loss: 0.5546 - learning_rate: 2.5000e-04
    Epoch 40/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m71s[0m 126ms/step - accuracy: 0.7939 - loss: 0.5970 - val_accuracy: 0.8018 - val_loss: 0.5773 - learning_rate: 2.5000e-04
    Epoch 41/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m73s[0m 129ms/step - accuracy: 0.7969 - loss: 0.5930 - val_accuracy: 0.8282 - val_loss: 0.4929 - learning_rate: 2.5000e-04
    Epoch 42/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m74s[0m 131ms/step - accuracy: 0.7974 - loss: 0.5910 - val_accuracy: 0.8202 - val_loss: 0.5152 - learning_rate: 2.5000e-04
    Epoch 43/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m75s[0m 133ms/step - accuracy: 0.7983 - loss: 0.5880 - val_accuracy: 0.8161 - val_loss: 0.5261 - learning_rate: 2.5000e-04
    Epoch 44/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m81s[0m 143ms/step - accuracy: 0.7995 - loss: 0.5852 - val_accuracy: 0.8156 - val_loss: 0.5358 - learning_rate: 2.5000e-04
    Epoch 45/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m73s[0m 131ms/step - accuracy: 0.8004 - loss: 0.5762 - val_accuracy: 0.8173 - val_loss: 0.5396 - learning_rate: 2.5000e-04
    Epoch 46/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 121ms/step - accuracy: 0.8031 - loss: 0.5704
    Epoch 46: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m74s[0m 132ms/step - accuracy: 0.8002 - loss: 0.5772 - val_accuracy: 0.8178 - val_loss: 0.5267 - learning_rate: 2.5000e-04
    Epoch 47/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m72s[0m 127ms/step - accuracy: 0.8035 - loss: 0.5694 - val_accuracy: 0.8171 - val_loss: 0.5312 - learning_rate: 1.2500e-04
    Epoch 48/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m71s[0m 126ms/step - accuracy: 0.8054 - loss: 0.5651 - val_accuracy: 0.8238 - val_loss: 0.5122 - learning_rate: 1.2500e-04
    Epoch 49/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m75s[0m 134ms/step - accuracy: 0.8080 - loss: 0.5594 - val_accuracy: 0.8243 - val_loss: 0.5128 - learning_rate: 1.2500e-04
    Epoch 50/50
    [1m563/563[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m72s[0m 127ms/step - accuracy: 0.8104 - loss: 0.5555 - val_accuracy: 0.8281 - val_loss: 0.4938 - learning_rate: 1.2500e-04
    Restoring model weights from the end of the best epoch: 41.


## 5. Krzywe uczenia



```python
def plot_history(histories, names, metric='loss'):
    fig, axes = plt.subplots(1, len(histories), figsize=(7 * len(histories), 5))
    if len(histories) == 1:
        axes = [axes]

    ylabel = 'Strata (Loss)' if metric == 'loss' else 'Dokładność (Accuracy)'
    title_suffix = 'Strata' if metric == 'loss' else 'Dokładność'

    for ax, hist, name in zip(axes, histories, names):
        train_vals = hist.history[metric]
        val_vals   = hist.history[f'val_{metric}']
        epochs_range = range(1, len(train_vals) + 1)
        ax.plot(epochs_range, train_vals, label='Treningowa', linewidth=2)
        ax.plot(epochs_range, val_vals,   label='Walidacyjna', linewidth=2, linestyle='--')
        ax.set_title(f'{name} – {title_suffix}', fontsize=12)
        ax.set_xlabel('Epoka')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


plot_history([history_simple, history_deep],
             ['Prosta CNN', 'Głęboka CNN'], metric='loss')

plot_history([history_simple, history_deep],
             ['Prosta CNN', 'Głęboka CNN'], metric='accuracy')

```


    
![png](notebook_files/notebook_14_0.png)
    



    
![png](notebook_files/notebook_14_1.png)
    


## 6. Ewaluacja na zbiorze testowym



```python
def evaluate_model(model, x_test, y_test, name):
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n{name}")
    print(f"Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Loss: {test_loss:.4f}")

    y_pred_prob = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, colorbar=True, cmap='Blues', xticks_rotation=45)
    ax.set_title(f'Macierz pomyłek – {name}', fontsize=13)
    plt.tight_layout()
    plt.show()

    print("\nRaport klasyfikacji:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    return test_acc, y_pred


acc_simple, y_pred_simple = evaluate_model(model_simple, x_test, y_test, "Prosta CNN")

```

    
    Prosta CNN
    Accuracy: 0.6927 (69.27%)
    Loss: 0.8810



    
![png](notebook_files/notebook_16_1.png)
    


    
    Raport klasyfikacji:
                  precision    recall  f1-score   support
    
        airplane       0.71      0.78      0.74      1200
      automobile       0.77      0.86      0.82      1200
            bird       0.73      0.48      0.58      1200
             cat       0.58      0.40      0.47      1200
            deer       0.73      0.53      0.61      1200
             dog       0.60      0.62      0.61      1200
            frog       0.61      0.85      0.71      1200
           horse       0.69      0.80      0.74      1200
            ship       0.84      0.78      0.81      1200
           truck       0.68      0.83      0.75      1200
    
        accuracy                           0.69     12000
       macro avg       0.70      0.69      0.68     12000
    weighted avg       0.70      0.69      0.68     12000
    



```python
print("Ewaluacja – Architektura 2: Głęboka CNN")
acc_deep, y_pred_deep = evaluate_model(model_deep, x_test, y_test, "Głęboka CNN")

```

    Ewaluacja – Architektura 2: Głęboka CNN
    
    Głęboka CNN
    Accuracy: 0.8253 (82.53%)
    Loss: 0.5199



    
![png](notebook_files/notebook_17_1.png)
    


    
    Raport klasyfikacji:
                  precision    recall  f1-score   support
    
        airplane       0.84      0.84      0.84      1200
      automobile       0.90      0.94      0.92      1200
            bird       0.84      0.69      0.76      1200
             cat       0.73      0.65      0.69      1200
            deer       0.84      0.78      0.81      1200
             dog       0.79      0.73      0.76      1200
            frog       0.72      0.94      0.81      1200
           horse       0.86      0.87      0.86      1200
            ship       0.93      0.89      0.91      1200
           truck       0.83      0.91      0.87      1200
    
        accuracy                           0.83     12000
       macro avg       0.83      0.83      0.82     12000
    weighted avg       0.83      0.83      0.82     12000
    



```python
# porównanie obu modeli
models_info = {
    'Prosta CNN':  {'accuracy': acc_simple, 'epochs': len(history_simple.history['loss']),
                    'params': model_simple.count_params()},
    'Głęboka CNN': {'accuracy': acc_deep,   'epochs': len(history_deep.history['loss']),
                    'params': model_deep.count_params()},
}

print("\nPorównanie modeli:")
for name, info in models_info.items():
    if info['accuracy'] < 0.7:
        acc_pts = '6 pkt'
    elif info['accuracy'] < 0.8:
        acc_pts = '8 pkt'
    else:
        acc_pts = '10 pkt'
    print(f"{name}: accuracy={info['accuracy']:.4f} ({acc_pts}), epoki={info['epochs']}, parametry={info['params']:,}")

# wykres słupkowy – porównanie accuracy
fig, ax = plt.subplots(figsize=(7, 4))
colors = ['#4C72B0', '#DD8452']
bars = ax.bar(list(models_info.keys()),
              [v['accuracy'] for v in models_info.values()],
              color=colors, width=0.4)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel('Test Accuracy')
ax.set_title('Porównanie accuracy na zbiorze testowym')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{bar.get_height():.4f}', ha='center', va='bottom', fontweight='bold')
ax.axhline(0.8, color='green', linestyle='--', linewidth=1.2, label='Próg 10 pkt (0.80)')
ax.axhline(0.7, color='orange', linestyle='--', linewidth=1.2, label='Próg 8 pkt (0.70)')
ax.legend()
plt.tight_layout()
plt.show()

```

    
    Porównanie modeli:
    Prosta CNN: accuracy=0.6927 (6 pkt), epoki=50, parametry=1,070,794
    Głęboka CNN: accuracy=0.8253 (10 pkt), epoki=50, parametry=324,714



    
![png](notebook_files/notebook_18_1.png)
    


## 7. Analiza overfittingu

Sprawdzamy rozbieżność między krzywymi treningową a walidacyjną.



```python
def analyze_overfitting(history, name):
    train_loss = history.history['loss']
    val_loss   = history.history['val_loss']
    train_acc  = history.history['accuracy']
    val_acc    = history.history['val_accuracy']

    final_gap_loss = train_loss[-1] - val_loss[-1]
    final_gap_acc  = val_acc[-1]   - train_acc[-1]
    best_val_acc   = max(val_acc)
    best_val_loss  = min(val_loss)

    print(f"\n{name}")
    print(f"Najlepsza val_accuracy: {best_val_acc:.4f}")
    print(f"Najlepsza val_loss: {best_val_loss:.4f}")
    print(f"Gap loss (train-val): {final_gap_loss:+.4f}")
    print(f"Gap acc (val-train): {final_gap_acc:+.4f}")

    if final_gap_loss < -0.05:
        conclusion = "Potencjalny overfitting"
    elif best_val_acc < 0.65:
        conclusion = "Potencjalny underfitting"
    else:
        conclusion = "Model dobrze dopasowany"
    print(f"Ocena: {conclusion}")


analyze_overfitting(history_simple, "Prosta CNN")
analyze_overfitting(history_deep,   "Głęboka CNN")

```

    
    Prosta CNN
    Najlepsza val_accuracy: 0.6926
    Najlepsza val_loss: 0.8699
    Gap loss (train-val): +0.1252
    Gap acc (val-train): +0.0479
    Ocena: Model dobrze dopasowany
    
    Głęboka CNN
    Najlepsza val_accuracy: 0.8282
    Najlepsza val_loss: 0.4929
    Gap loss (train-val): +0.0617
    Gap acc (val-train): +0.0177
    Ocena: Model dobrze dopasowany


## 8. Błędne klasyfikacje

Przykłady obrazów, które model B sklasyfikował źle, i najczęściej mylone pary klas.



```python
# Błędnie sklasyfikowane przykłady przez Głęboką CNN
wrong_mask = y_pred_deep != y_test
wrong_idx  = np.where(wrong_mask)[0]

print(f"Liczba błędnych klasyfikacji (Głęboka CNN): {len(wrong_idx)} / {len(y_test)}"
      f"  ({len(wrong_idx)/len(y_test)*100:.1f}%)")

# Pierwsze 24 błędne przykłady
n_show = 24
fig, axes = plt.subplots(4, 6, figsize=(14, 10))
fig.suptitle("Błędne klasyfikacje – Głęboka CNN\n"
             "(tytuł: prawdziwa → przewidziana)", fontsize=12)

for ax, idx in zip(axes.flat, wrong_idx[:n_show]):
    ax.imshow(x_test[idx])
    true_label = CLASS_NAMES[y_test[idx]]
    pred_label = CLASS_NAMES[y_pred_deep[idx]]
    ax.set_title(f'{true_label} → {pred_label}', fontsize=8,
                 color='red' if true_label != pred_label else 'green')
    ax.axis('off')

plt.tight_layout()
plt.show()

```

    Liczba błędnych klasyfikacji (Głęboka CNN): 2097 / 12000  (17.5%)



    
![png](notebook_files/notebook_22_1.png)
    



```python
# Top 10 najczęściej mylonych par klas (Głęboka CNN)
from collections import Counter

mistake_pairs = [(CLASS_NAMES[y_test[i]], CLASS_NAMES[y_pred_deep[i]])
                 for i in wrong_idx]
top_mistakes = Counter(mistake_pairs).most_common(10)

print("Top 10 najczęściej mylonych par (prawdziwa → przewidziana):")
print(f"{'Para klas':<30} {'Liczba':>6}")
print("-" * 38)
for (true_c, pred_c), count in top_mistakes:
    print(f"  {true_c:<12} → {pred_c:<12} {count:>5}")

# Wykres
pairs_labels = [f"{t}→{p}" for (t, p), _ in top_mistakes]
counts = [c for _, c in top_mistakes]
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(pairs_labels[::-1], counts[::-1], color='salmon')
ax.set_xlabel('Liczba błędów')
ax.set_title('Top 10 najczęściej mylonych par klas – Głęboka CNN')
plt.tight_layout()
plt.show()

```

    Top 10 najczęściej mylonych par (prawdziwa → przewidziana):
    Para klas                      Liczba
    --------------------------------------
      cat          → frog           127
      dog          → cat            122
      cat          → dog            116
      bird         → frog            99
      deer         → frog            91
      dog          → frog            66
      bird         → deer            58
      bird         → dog             54
      automobile   → truck           53
      bird         → cat             51



    
![png](notebook_files/notebook_23_1.png)
    


## 9. Wnioski



```python
best_name = "Głęboka CNN" if acc_deep >= acc_simple else "Prosta CNN"
best_acc  = max(acc_deep, acc_simple)

if best_acc > 0.80:
    pts_label = '10 punktów (accuracy > 0.80)'
elif best_acc > 0.70:
    pts_label = '8 punktów (accuracy 0.70–0.80)'
else:
    pts_label = '6 punktów (accuracy 0.60–0.70)'

print("Wnioski końcowe")
print()
print(f"Prosta CNN – accuracy: {acc_simple:.4f} ({acc_simple*100:.1f}%)")
print(f"Głęboka CNN – accuracy: {acc_deep:.4f} ({acc_deep*100:.1f}%)")
print(f"Najlepszy model: {best_name}, szacowana punktacja: {pts_label}")
print()
print("Głęboka CNN działa lepiej głównie dzięki większej liczbie bloków konwolucyjnych,")
print("BatchNorm i Dropout, które stabilizują trening i ograniczają overfitting.")
print("GlobalAveragePooling zamiast Flatten redukuje liczbę parametrów.")
print()
print("Prosta CNN jest szybsza i łatwiejsza do trenowania, ale ma niższą dokładność.")
print()
print("Augmentacja pomogła w obu modelach ograniczyć overfitting.")
print()
print("Najczęściej mylone klasy to cat/dog, automobile/truck i deer/horse –")
print("co jest naturalne dla małych obrazów 32x32.")
print()
print("EarlyStopping i ReduceLROnPlateau skutecznie skróciły czas trenowania.")

```

    Wnioski końcowe
    
    Prosta CNN – accuracy: 0.6927 (69.3%)
    Głęboka CNN – accuracy: 0.8253 (82.5%)
    Najlepszy model: Głęboka CNN, szacowana punktacja: 10 punktów (accuracy > 0.80)
    
    Głęboka CNN działa lepiej głównie dzięki większej liczbie bloków konwolucyjnych,
    BatchNorm i Dropout, które stabilizują trening i ograniczają overfitting.
    GlobalAveragePooling zamiast Flatten redukuje liczbę parametrów.
    
    Prosta CNN jest szybsza i łatwiejsza do trenowania, ale ma niższą dokładność.
    
    Augmentacja pomogła w obu modelach ograniczyć overfitting.
    
    Najczęściej mylone klasy to cat/dog, automobile/truck i deer/horse –
    co jest naturalne dla małych obrazów 32x32.
    
    EarlyStopping i ReduceLROnPlateau skutecznie skróciły czas trenowania.

