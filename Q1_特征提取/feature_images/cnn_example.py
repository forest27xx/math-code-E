
# 简单CNN模型示例 (需要安装 tensorflow/keras)

import tensorflow as tf
from tensorflow.keras import layers, models

def create_simple_cnn(input_shape, num_classes):
    """创建简单的CNN模型"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),

        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    return model

# 使用示例:
# model = create_simple_cnn(input_shape=(16, 16, 1), num_classes=4)
# model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test))
