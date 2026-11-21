"""Larger laptop/RPi temporal prototype. No claim of Nicla compatibility."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="lipread")
class FrameEncoder(tf.keras.layers.Layer):
    """Apply one shared CNN to all frames in a single vectorized operation."""
    def __init__(self, height=64, width=96, embedding=96, **kwargs):
        super().__init__(**kwargs)
        self.height, self.width, self.embedding = height, width, embedding
        self.encoder = tf.keras.Sequential([
            tf.keras.layers.Input((height, width, 1)),
            tf.keras.layers.Conv2D(16, 5, strides=2, padding="same", use_bias=False),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(),
            tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(),
            tf.keras.layers.Conv2D(64, 3, strides=2, padding="same", use_bias=False),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(),
            tf.keras.layers.AveragePooling2D(2), tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(embedding, activation="relu"),
        ], name="spatial_encoder")

    def call(self, x, training=False):
        shape = tf.shape(x)
        frames = tf.reshape(x, (-1, self.height, self.width, 1))
        encoded = self.encoder(frames, training=training)
        return tf.reshape(encoded, (shape[0], shape[1], self.embedding))

    def get_config(self):
        return super().get_config() | {"height": self.height, "width": self.width, "embedding": self.embedding}


def build_research_model(config, classes, regularization='standard'):
    if regularization not in {'standard','light'}:raise ValueError('Unknown regularization')
    inputs = tf.keras.Input((config['sequence_frames'], config['image_height'], config['image_width'], 1))
    x = FrameEncoder(config['image_height'], config['image_width'], name="frame_encoder")(inputs)
    for i, dilation in enumerate([1, 2, 4]):
        residual = x
        for j in range(2):
            x = tf.keras.layers.Conv1D(96, 3, padding="same", dilation_rate=dilation,
                                       name=f"temporal_{i}_{j}")(x)
            x = tf.keras.layers.LayerNormalization()(x)
            x = tf.keras.layers.Activation("relu")(x)
            x = tf.keras.layers.SpatialDropout1D(.05 if regularization=='light' else .15)(x)
        x = tf.keras.layers.Add()([x, residual])
    x = tf.keras.layers.Concatenate()([
        tf.keras.layers.GlobalAveragePooling1D()(x), tf.keras.layers.GlobalMaxPooling1D()(x)])
    x = tf.keras.layers.Dense(96, activation="relu")(x)
    x = tf.keras.layers.Dropout(.2 if regularization=='light' else .4)(x)
    outputs = tf.keras.layers.Dense(classes, activation="softmax", name="word_classifier")(x)
    return tf.keras.Model(inputs, outputs, name="frame_cnn_temporal_convolution")


def normalize_video(x):
    x = tf.cast(x, tf.float32) / 255.
    return (x - tf.reduce_mean(x)) / tf.maximum(tf.math.reduce_std(x), .05)


def augment_video(x):
    """Same spatial transform for every frame; train-only timing variation."""
    length = tf.shape(x)[0]
    position = tf.cast(tf.range(length), tf.float32)
    center = tf.cast(length - 1, tf.float32) / 2
    speed = tf.random.uniform((), .85, 1.15)
    offset = tf.random.uniform((), -4., 4.)
    indexes = tf.cast(tf.round((position-center)*speed + center + offset), tf.int32)
    x = tf.gather(x, tf.clip_by_value(indexes, 0, length-1))
    image = tf.transpose(tf.cast(x[..., 0], tf.float32), (1, 2, 0))
    image = tf.pad(image, [[3, 3], [5, 5], [0, 0]], mode="REFLECT")
    image = tf.image.random_crop(image, (tf.shape(x)[1], tf.shape(x)[2], length))
    x = tf.transpose(image, (2, 0, 1))[..., None]
    x = tf.clip_by_value(x*tf.random.uniform((), .85, 1.15) + tf.random.uniform((), -8., 8.), 0., 255.)
    return normalize_video(x)
