# KAN-STGNN Project

This project implements **KAN-Enhanced Spatiotemporal Graph Neural Network (KAN-STGNN)** for urban traffic flow prediction.

## Project Structure
- `dataset/traffic_data.csv` → synthetic dataset (1000 rows)
- `kanstgnn/ksfd.py` → Kolmogorov-Arnold Spatial Functional Decomposition
- `kanstgnn/atd_kgf.py` → Adaptive Temporal Dynamics with KAN-Gated Fusion
- `kanstgnn/model.py` → KAN-STGNN model combining spatial + temporal
- `kanstgnn/utils.py` → Dataset loader
- `main.py` → Run training and evaluation

## Dataset
Synthetic dataset of 1000 rows, with:
- timestamp, node_id, traffic_speed, traffic_flow, occupancy, adjacency_feat

## Install
```
pip install -r requirements.txt
```

## Run
```
python main.py
```
