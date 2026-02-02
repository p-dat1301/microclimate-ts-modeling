import sys
sys.path.append('.')

import pandas as pd
import numpy as np
from src.data_processor import prepare_training_data, impute_missing_values
from src.model import build_model
from src.training_utils import train_model
from tensorflow.keras.models import load_model

# Configuration
CONFIG = {
    'column': 'CO', #Pm25, Hr, Temp
    'window_size': 24,
    'predict_length': 24,
    'phase1_epochs': 50,
    'phase2_epochs': 200,
    'batch_size': 32,
    'learning_rate': 0.001,
    'learning_rate_phase2': 0.0001,  # Lower LR for fine-tuning
    'patience': 10,
    'model_phase1_path': 'models/model_CoV1.keras',
    'model_phase2_path': 'models/model_CoV2.keras'
}

def phase1_training():
    """
    Train model với 2022.csv
    """
    # Load data
    df = pd.read_csv('data/2022.csv', index_col='Local Time', parse_dates=True)
    
    # Handle missing values
    df = impute_missing_values(df, strategy='mean')
    
    # Extract column
    data = df[[CONFIG['column']]].copy()
    print(f"[Phase 1] Data shape: {data.shape}")
    print(f"[Phase 1] Statistics:\n{data.describe()}\n")
    
    # Prepare training data
    data_info_1 = prepare_training_data(
        data,
        CONFIG['column'],
        window_size=CONFIG['window_size'],
        predict_length=CONFIG['predict_length'],
        test_size=0.3
    )
    
    print(f"[Phase 1] X_train shape: {data_info_1['x_train'].shape}")
    print(f"[Phase 1] X_val shape: {data_info_1['x_val'].shape}")
    print(f"[Phase 1] X_test shape: {data_info_1['x_test'].shape}")
    
    # Build model
    print("\n[Phase 1] Building model...")
    model = build_model(
        CONFIG['window_size'],
        CONFIG['predict_length'],
        learning_rate=CONFIG['learning_rate']
    )
    model.summary()
    
    # Train model phase1 
    history_1 = train_model(
        model,
        data_info_1['x_train'],
        data_info_1['y_train'],
        data_info_1['x_val'],
        data_info_1['y_val'],
        epochs=CONFIG['phase1_epochs'],
        batch_size=CONFIG['batch_size'],
        model_save_path=CONFIG['model_phase1_path'],
        patience=CONFIG['patience']
    )
    return data_info_1

def phase2_training():
    """
    Fine-tune model với data.csv
    """
    # Load model từ phase 1
    try:
        model = load_model(CONFIG['model_phase1_path'])
    except FileNotFoundError:
        return None
    
    # Load data
    df = pd.read_csv('data/data.csv', index_col='Local Time', parse_dates=True)
    
    # Handle missing values
    df = impute_missing_values(df, strategy='mean')
    
    # Extract column
    data = df[[CONFIG['column']]].copy()
    print(f"[Phase 2] Data shape: {data.shape}")
    print(f"[Phase 2] Statistics:\n{data.describe()}\n")
    
    # Prepare training data
    print("[Phase 2] Preparing training data...")
    data_info_2 = prepare_training_data(
        data,
        CONFIG['column'],
        window_size=CONFIG['window_size'],
        predict_length=CONFIG['predict_length'],
        test_size=0.3
    )
    
    print(f"[Phase 2] X_train shape: {data_info_2['x_train'].shape}")
    print(f"[Phase 2] X_val shape: {data_info_2['x_val'].shape}")
    print(f"[Phase 2] X_test shape: {data_info_2['x_test'].shape}")
    
    # Compile model với learning rate thấp hơn
    print("\n[Phase 2] Compiling model with lower learning rate for fine-tuning...")
    
    from tensorflow.keras.optimizers import Adam
    optimizer = Adam(learning_rate=CONFIG['learning_rate_phase2'], amsgrad=True)
    model.compile(loss='mse', optimizer=optimizer)
    print(f"[Phase 2] Learning rate set to: {CONFIG['learning_rate_phase2']}")
    
    # Train model phase2
    history_2 = train_model(
        model,
        data_info_2['x_train'],
        data_info_2['y_train'],
        data_info_2['x_val'],
        data_info_2['y_val'],
        epochs=CONFIG['phase2_epochs'],
        batch_size=CONFIG['batch_size'],
        model_save_path=CONFIG['model_phase2_path'],
        patience=CONFIG['patience']
    )
    
    return data_info_2

def main():
    print("\n" + "#"*60)
    print("# TWO-PHASE TRAINING FOR CO MODEL")
    print("#"*60)
    
    # Giai đoạn 1
    data_info_1 = phase1_training()
    
    # Giai đoạn 2
    data_info_2 = phase2_training()


if __name__ == '__main__':
    main()
