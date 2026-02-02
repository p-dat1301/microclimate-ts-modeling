"""
Module chứa các hàm hỗ trợ training và prediction
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compile_model(model, learning_rate: float = 0.001):
    """
    Compile model với Adam optimizer
    
    Args:
        model: Keras model
        learning_rate: Learning rate
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, amsgrad=True)
    model.compile(loss='mse', optimizer=optimizer)
    return model


def train_model(model, x_train, y_train, x_val, y_val, 
                epochs: int = 50, batch_size: int = 32, 
                model_save_path: str = None, patience: int = 10):
    """
    Train model với Early Stopping và Model Checkpoint
    
    Args:
        model: Keras model
        x_train: Training data
        y_train: Training labels
        x_val: Validation data
        y_val: Validation labels
        epochs: Number of epochs
        batch_size: Batch size
        model_save_path: Path để save model
        patience: Early stopping patience
        
    Returns:
        history: Training history
    """
    callbacks = []
    
    if model_save_path:
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        checkpoint = ModelCheckpoint(
            model_save_path,
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        )
        callbacks.append(checkpoint)
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )
    callbacks.append(early_stop)
    
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def predict(model, x_data, sc_y):
    """
    Dự báo và inverse scale
    
    Args:
        model: Trained model
        x_data: Input data
        sc_y: Y scaler
        
    Returns:
        np.ndarray: Predictions
    """
    pred_std = model.predict(x_data)
    pred = sc_y.inverse_transform(pred_std)
    return pred


def evaluate_model(y_true, y_pred):
    """
    Evaluate model performance
    
    Args:
        y_true: True values
        y_pred: Predictions
        
    Returns:
        dict: Metrics (MSE, MAE, RMSE, R2)
    """
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    return {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2
    }


def make_predictions_on_test(model, x_test, y_test, sc_y):
    """
    Make predictions trên test set và evaluate
    
    Args:
        model: Trained model
        x_test: Test data
        y_test: Test labels (scaled)
        sc_y: Y scaler
        
    Returns:
        dict: Predictions, actuals, và metrics
    """
    # Predictions
    y_pred_std = model.predict(x_test)
    y_pred = sc_y.inverse_transform(y_pred_std)
    
    # Inverse transform actuals
    y_actual = sc_y.inverse_transform(y_test)
    
    # Flatten for metrics calculation
    y_actual_flat = y_actual.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Metrics
    metrics = evaluate_model(y_actual_flat, y_pred_flat)
    
    return {
        'predictions': y_pred,
        'actuals': y_actual,
        'predictions_flat': y_pred_flat,
        'actuals_flat': y_actual_flat,
        'metrics': metrics
    }


def load_model(model_path: str):
    """
    Load saved model
    
    Args:
        model_path: Path to saved model
        
    Returns:
        Loaded model
    """
    return tf.keras.models.load_model(model_path)
