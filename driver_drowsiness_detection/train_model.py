import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

dataset_path = 'dataset'
open_eyes_path = os.path.join(dataset_path, 'open_eyes')
closed_eyes_path = os.path.join(dataset_path, 'closed_eyes')


img_size = (64, 64)
batch_size = 32
epochs = 20

def load_data():
    """Load and preprocess the dataset."""
    images = []
    labels = []

    if os.path.exists(open_eyes_path):
        for img_name in os.listdir(open_eyes_path):
            img_path = os.path.join(open_eyes_path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, img_size)
                img = img / 255.0
                images.append(img)
                labels.append(0)
    if os.path.exists(closed_eyes_path):
        for img_name in os.listdir(closed_eyes_path):
            img_path = os.path.join(closed_eyes_path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, img_size)
                img = img / 255.0 
                images.append(img)
                labels.append(1)

    if not images:
        print("No images found in dataset folders. Please prepare the dataset.")
        return None, None

    images = np.array(images)
    labels = np.array(labels)
    labels = to_categorical(labels, num_classes=2)

    return images, labels

def build_model():
    """Build the CNN model."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(img_size[0], img_size[1], 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_model():
    """Train the model."""
    print("Loading dataset...")
    images, labels = load_data()
    if images is None:
        return
    print(f"Dataset loaded: {images.shape[0]} images")
    X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42)
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )
    datagen.fit(X_train)
    model = build_model()
    print("Model built. Starting training...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=batch_size),
        steps_per_epoch=len(X_train) // batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val)
    )
    model.save('eye_model.h5')
    print("Model saved as 'eye_model.h5'")
    val_loss, val_acc = model.evaluate(X_val, y_val)
    print(f"Validation Accuracy: {val_acc:.2f}")

if __name__ == "__main__":
    train_model()
