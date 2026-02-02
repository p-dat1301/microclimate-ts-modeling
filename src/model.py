"""
Module để xây dựng mô hình TCN+GRU cho time series forecasting
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv1D, DepthwiseConv1D, LayerNormalization, 
    Dropout, Dense, GRU, Add, ReLU
)
from tensorflow.keras.initializers import HeNormal
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model


def build_model(window_size, predict_length, learning_rate=0.001):
    """
    Xây dựng mô hình kết hợp TCN (Temporal Convolutional Network) và GRU.
    
    Args:
        window_size (int): Kích thước cửa sổ đầu vào (input window).
        predict_length (int): Số bước dự báo đầu ra (output length).
        learning_rate (float): Tốc độ học cho optimizer Adam.
        
    Returns:
        model: Mô hình Keras đã được compile.
    """
    inputs = Input(shape=(window_size, 1))

    # Block 1
    x = Conv1D(filters=128, kernel_size=1, padding='causal',
               kernel_initializer=HeNormal())(inputs)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    residual = x
    x = DepthwiseConv1D(kernel_size=3, dilation_rate=1, padding='same')(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    x = Dropout(0.2)(x)
    x = Add()([x, residual])   # Skip connection

    # Block 2
    x = Conv1D(filters=64, kernel_size=1, padding='causal',
               kernel_initializer=HeNormal())(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    residual = x
    x = DepthwiseConv1D(kernel_size=3, dilation_rate=2, padding='same')(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    x = Dropout(0.2)(x)
    x = Add()([x, residual])   # Skip connection

    # Block 3
    x = Conv1D(filters=32, kernel_size=1, padding='causal',
               kernel_initializer=HeNormal())(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    residual = x
    x = DepthwiseConv1D(kernel_size=3, dilation_rate=4, padding='same')(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    x = Dropout(0.2)(x)
    x = Add()([x, residual])

    # Block 4
    x = Conv1D(filters=16, kernel_size=1, padding='causal',
               kernel_initializer=HeNormal())(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    residual = x
    x = DepthwiseConv1D(kernel_size=3, dilation_rate=8, padding='same')(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    x = Dropout(0.2)(x)
    x = Add()([x, residual])

    # Block 5
    x = Conv1D(filters=8, kernel_size=1, padding='causal',
               kernel_initializer=HeNormal())(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    residual = x
    x = DepthwiseConv1D(kernel_size=3, dilation_rate=16, padding='same')(x)
    x = ReLU()(x)
    x = LayerNormalization()(x)
    x = Dropout(0.2)(x)
    x = Add()([x, residual])

    # Dense + GRU head
    x = Dense(256, activation="relu")(x)
    x = GRU(predict_length)(x)
    x = Dropout(0.2)(x)
    outputs = Dense(predict_length)(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(loss='mse',
                  optimizer=Adam(learning_rate=learning_rate, amsgrad=True))
    return model
