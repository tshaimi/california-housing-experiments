# California Housing: Neural Network Architectures and Outlier Handling

Two experiments on the California housing data (about 20,000 districts), each asking what actually changes model quality. Course work, Hult International Business School (Spring 2026).

## 1. Neural network architectures (`neural_network_architectures.ipynb`)
I compared three fully connected Keras networks for predicting median house value (Adam, ReLU, 100 epochs, scaled inputs, 80/20 split):

| Model | Hidden layers | Test MAE |
|---|---|---|
| 1 (narrow funnel) | 64, 32, 16, 8, 4, 2 | about $207,000 |
| **2 (wide funnel)** | **512, 256, 128, 64, 32, 16** | **about $36,700** |
| 3 (paired layers) | 64, 64, 32, 32, 16, 16 | about $38,500 |

The narrow funnel squeezes everything through 2 units before the output and fails to learn. The wider networks do far better, and doubling layers (Model 3) gets close to the much larger Model 2.

## 2. Outliers: IQR vs. Z-score vs. Isolation Forest (`outlier_removal_and_isolation_forest.ipynb`)
I used the same linear regression with different ways of removing outliers before training:

| Cleaning | Rows kept | RMSE | R² |
|---|---|---|---|
| None (baseline) | 20,640 | 0.801 | 0.510 |
| Z-score | 19,794 | 0.734 | 0.563 |
| **IQR** | **16,312** | **0.609** | **0.576** |
| Isolation Forest (5% contamination) | 19,608 | 0.684 | |
| Isolation Forest (21%) | 16,305 | 0.686 | |
| Isolation Forest (auto) | 19,050 | 0.707 | |

IQR gives the lowest error but removes 21% of the data, so part of its gain is simply predicting an easier subset. Isolation Forest at the same 21% removal does worse, which shows that *which* points are removed matters, not only how many.

**Stack:** Python, TensorFlow/Keras, scikit-learn (LinearRegression, IsolationForest), pandas
