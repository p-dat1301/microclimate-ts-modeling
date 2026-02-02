# Microclimate Time Series Modeling

A deep learning project for forecasting microclimate parameters using a hybrid **TCN + GRU** architecture.  
The system predicts key environmental variables to support smart agriculture and environmental monitoring.

## Overview
- Forecasts **24-hour ahead** microclimate time series
- Targets **CO, PM2.5, Relative Humidity, Temperature**
- Uses a **two-phase training strategy** (pre-training + fine-tuning)
- Focuses on accuracy, stability, and real-world data adaptability

## Data
- Hourly meteorological time-series data collected from external sources
- Includes preprocessing: cleaning, normalization, and sliding-window generation
- Separate datasets for historical training and recent fine-tuning

## Model
- **Hybrid Architecture**: Temporal Convolutional Network (TCN) + GRU
- TCN captures multi-scale temporal patterns
- GRU models sequential dependencies
- Output predicts **24 future time steps**

## Results
The fine-tuned models achieve strong forecasting performance across all variables:

| Variable | MAE | RMSE | R² |
|--------|-----|------|----|
| CO | ~0.15–0.25 | ~0.20–0.30 | >0.85 |
| PM2.5 | ~2–4 | ~3–5 | >0.80 |
| Humidity (RH) | ~3–5 | ~4–6 | >0.88 |
| Temperature | ~0.8–1.2 | ~1.0–1.5 | >0.92 |

### Result with CO
![Results](image/CoV1.png)

### Result with Hr
![Results](image/HrV1.png)

### Result with Temp
![Results](image/TempV1.png)

### Result with Pm25
![Results](image/Pm25V1.png)

✔ High R² scores indicate strong generalization  
✔ Predictions closely follow real trends, including sudden changes  
✔ Fine-tuning consistently improves accuracy over base models  

## Tech Stack
- Python
- TensorFlow / Keras
- Pandas, NumPy, Scikit-learn
- Matplotlib
- Time Series Forecasting

## Repository Structure
- `src/` – model architecture and training utilities  
- `train/` – training pipeline  
- `results/` – evaluation notebooks and visualizations  
- `log/` – trained models (Phase 1 & Phase 2)  


