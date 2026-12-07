"""Architecture for Studio Keras Expert Mode after the packed Raw Data block.

Replace the architecture section only. Keep Studio's generated data-loading,
label handling, compile/fit/export code. Verify 40,960 input features first.
"""
import tensorflow as tf


def build_lip_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(40960,)),
        # Export is already normalized and flattened in height,width,time order.
        tf.keras.layers.Reshape((40, 64, 16)),
        tf.keras.layers.RandomTranslation(.04, .04, fill_mode="reflect"),
        tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
        tf.keras.layers.Conv2D(12, 3, strides=2, padding="same", activation="relu"),
        tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(.3),
        tf.keras.layers.Dense(16, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(.001)),
        tf.keras.layers.Dense(4, activation="softmax"),
    ], name="packed_mouth_temporal_cnn")


model = build_lip_model()
