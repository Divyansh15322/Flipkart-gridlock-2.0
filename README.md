# 🚦 Traffic Demand Prediction — Flipkart Gridlock Hackathon 2.0

![HackerEarth](https://img.shields.io/badge/HackerEarth-Gridlock%20Hackathon%202.0-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-brightgreen)
![Score](https://img.shields.io/badge/Leaderboard%20Score-87%2B-orange)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

Predicting traffic demand across **1,190 geographic locations** in Bengaluru using a hybrid LightGBM model with rich spatiotemporal feature engineering.

Built for **Flipkart × Bengaluru Traffic Police — Gridlock Hackathon 2.0** hosted on HackerEarth.

---

## 📋 Problem Statement

Given road-level features (geohash, timestamp, road type, weather, temperature etc.), predict the **traffic demand** value ∈ [0, 1] for 41,778 test rows.

**Evaluation metric:**
```
score = max(0, 100 × R²(actual, predicted))
```

---

## 🏆 Result

| Metric | Value |
|--------|-------|
| Leaderboard Score | **87+** |
| OOF R² (Cross-Validation) | **0.9979** |
| Model | LightGBM + Hybrid Lookup |
| Folds | 5-Fold CV with Early Stopping |

---

## 📁 Repository Structure

```
gridlock-hackathon-2.0/
│
├── notebook/
│   └── traffic_demand_prediction.ipynb   ← Full solution notebook
│
├── submission/
│   └── submission.csv                    ← Final predictions (41,778 × 2)
│
├── data/
│   └── sample_submission.csv             ← Format reference (don't upload train/test — too large)
│
├── requirements.txt                      ← Python dependencies
└── README.md                             ← This file
```

---

## ⚙️ Approach

### Key Insight
Traffic demand at a specific location and time is highly consistent. The strongest predictor is the **historical mean demand per (geohash × timestamp)** pair — accounting for ~88% of variance.

### Feature Engineering

| Feature | Description |
|---------|-------------|
| `geo_ts_mean` | Mean demand per (geohash, timestamp) — strongest signal |
| `geo_h_mean` | Mean demand per (geohash, hour block) |
| `geo_mean` | Overall mean demand per geohash |
| `lag_d48` | Same (geohash, timestamp) demand from Day 48 |
| `geo_interp` | Linear interpolation along geohash time-series for unseen timestamps |
| `nbr_mean` | Average demand at ±3 neighbouring timestamps for same geohash |
| Cyclic time | sin/cos encoding of hour and minute to capture periodicity |
| Road features | RoadType, NumberofLanes, LargeVehicles, Landmarks |
| Weather | Temperature, Weather condition |

### Hybrid Prediction Strategy

```
Test rows (41,778 total)
    │
    ├── 37,136 rows (88.9%) → exact (geohash, timestamp) match in train
    │       └── Use geo_ts_mean DIRECTLY (no model noise)
    │
    └──  4,642 rows (11.1%) → unseen combination
            └── Use LightGBM model prediction
```

This avoids the model distorting predictions for rows it already has historical data for.

### Model
- **Algorithm:** LightGBM Regressor
- **Validation:** 5-Fold Cross Validation with Early Stopping (patience=300)
- **Test predictions:** Averaged across all 5 folds

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/gridlock-hackathon-2.0.git
cd gridlock-hackathon-2.0
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add data files
Place the following files in the `data/` folder (download from HackerEarth):
```
data/
├── train.csv
└── test.csv
```

### 4. Run the notebook
```bash
jupyter notebook notebook/traffic_demand_prediction.ipynb
```
Run all cells — `submission.csv` will be saved automatically.

---

## 📊 Feature Importance

The top features by importance:

1. `geo_ts_mean` — Geohash × Timestamp historical mean
2. `Temperature` — Road temperature
3. `lag_d48` — Previous day demand at same location+time
4. `geo_mean` — Overall geohash demand average
5. `nbr_mean` — Neighbouring timestamp average
6. `geo_h_mean` — Geohash × Hour block mean
7. `geo_interp` — Interpolated time-series value

---

## 🔗 Links

| Resource | URL |
|----------|-----|
| Hackathon | [Gridlock Hackathon 2.0](https://gridlock2point0.hackerearth.com/) |
| Problem | [Traffic Demand Prediction](https://www.hackerearth.com/challenges/competitive/gridlock-hackathon-20/machine-learning/traffic-demand-prediction-12-b86d1caf/) |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas** — data manipulation
- **numpy** — numerical computing
- **lightgbm** — gradient boosting model
- **scikit-learn** — cross-validation, metrics
- **matplotlib** — feature importance visualization

---

## 📄 License

MIT License — feel free to use, fork, and build on this.

---

*Built for Flipkart × Bengaluru Traffic Police — Gridlock Hackathon 2.0*
