"""
Module để xử lý và chuẩn bị dữ liệu cho training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer




def impute_missing_values(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """
    Impute missing values
    
    Args:
        df: Input DataFrame
        strategy: 'mean', 'median', 'most_frequent'
        
    Returns:
        pd.DataFrame: DataFrame sau khi impute
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    imputer = SimpleImputer(strategy=strategy)
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    return df


def create_window(X: np.ndarray, y: np.ndarray, window_size: int, predict_length: int):
    """
    Tạo sliding window cho time series
    
    Args:
        X: Input array shape (n_samples, n_features)
        y: Target array shape (n_samples, n_targets)
        window_size: Kích thước cửa sổ input
        predict_length: Số bước cần dự báo
        
    Returns:
        tuple: (X_windows, y_windows)
    """
    X_out = []
    y_out = []
    
    for i in range(len(X) - window_size - predict_length + 1):
        X_out.append(X[i:i+window_size])
        y_out.append(y[i+window_size:i+window_size+predict_length])
    
    return np.array(X_out), np.array(y_out)


def prepare_training_data(df: pd.DataFrame, column: str, window_size: int = 24, 
                         predict_length: int = 24, test_size: float = 0.3):
    """
    Chuẩn bị dữ liệu cho training
    
    Args:
        df: Input DataFrame với datetime index
        column: Tên cột để dùng làm target
        window_size: Kích thước cửa sổ input
        predict_length: Số bước dự báo
        test_size: Tỉ lệ test set
        
    Returns:
        dict: Chứa train/val/test data, scaler, và metadata
    """
    from sklearn.model_selection import train_test_split
    
    # Lấy dữ liệu
    data_input = df[[column]].values
    target = df[[column]].values
    
    # Scale dữ liệu
    sc_x = StandardScaler()
    sc_y = StandardScaler()
    
    data_std = sc_x.fit_transform(data_input)
    target_std = sc_y.fit_transform(target)
    
    # Tạo windows
    X, y = create_window(data_std, target_std, window_size, predict_length)
    
    # Split data
    x_train, x_temp, y_train, y_temp = train_test_split(X, y, test_size=test_size, random_state=42)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42)
    
    return {
        'x_train': x_train,
        'y_train': y_train,
        'x_val': x_val,
        'y_val': y_val,
        'x_test': x_test,
        'y_test': y_test,
        'sc_x': sc_x,
        'sc_y': sc_y,
        'window_size': window_size,
        'predict_length': predict_length
    }
