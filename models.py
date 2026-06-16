"""CNN architectures for CIFAR-10 image classification.

Two models are compared in this project:
- SimpleCNN: 2-block convolutional baseline with Dropout (~1.07M parameters)
- DeepCNN:   3-block CNN with BatchNorm, Dropout, and GlobalAveragePooling (~324k parameters)
"""

from keras import Input, Model, Sequential, layers


def build_augmentation() -> Sequential:
    """Standard augmentation pipeline used by both models during training."""
    return Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="data_augmentation",
    )


def build_simple_cnn(input_shape=(32, 32, 3), num_classes=10) -> Model:
    """Baseline CNN: 2 conv layers + Flatten + Dense.

    ~1.07M parameters. Achieves ~69% test accuracy on CIFAR-10.
    """
    inputs = Input(shape=input_shape)
    x = build_augmentation()(inputs)

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs, name="SimpleCNN")


def build_deep_cnn(input_shape=(32, 32, 3), num_classes=10) -> Model:
    """Deeper CNN: 3 conv blocks with BatchNorm, Dropout, and GlobalAveragePooling.

    Lighter than the simple model (~324k params) thanks to GAP instead of Flatten.
    Achieves ~82.5% test accuracy on CIFAR-10.
    """
    inputs = Input(shape=input_shape)
    x = build_augmentation()(inputs)

    # Block 1 — 32 filters
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 2 — 64 filters
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    # Block 3 — 128 filters
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.4)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs, name="DeepCNN")


if __name__ == "__main__":
    simple = build_simple_cnn()
    deep = build_deep_cnn()
    print(f"SimpleCNN: {simple.count_params():,} parameters")
    print(f"DeepCNN:   {deep.count_params():,} parameters")
