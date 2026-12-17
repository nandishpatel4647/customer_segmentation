# Customer Segmentation using Unsupervised Learning (RFM + K-Means, Hierarchical, DBSCAN)

Group e-commerce customers into meaningful segments so marketing can send **targeted offers instead of one identical email to everyone**. Raw transactions are turned into **RFM** (Recency, Frequency, Monetary) features, and three clustering algorithms are applied and compared: **K-Means**, **Agglomerative (Hierarchical)** and **DBSCAN**.

## Dataset
**Online Retail II** – real transactions of a UK online retailer (Dec 2009 – Dec 2011, ~1.07 M rows).
- UCI: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Kaggle mirror: https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci

Only UK customers are used. After removing null CustomerIDs, returns/cancellations and zero-price rows: **725,250 transactions, 5,350 customers**. The dataset is not stored in this repo (45 MB).

## Video
**Video walkthrough:** _paste your Google Drive / YouTube (unlisted) link here_

## Results at a glance
| Algorithm | Hyper-parameters | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Noise |
|---|---|---|---|---|---|---|
| **K-Means** | k = 5 | 5 | **0.384** | **0.858** | **5,887** | 0% |
| Agglomerative | Ward, n = 4 | 4 | 0.371 | 0.879 | 4,867 | 0% |
| DBSCAN | eps = 0.5, min_samples = 5 | 2 | 0.334* | 1.027* | 3,121* | 0.5% |

\*computed on non-noise points only. **K-Means is recommended** (best on all three metrics, stable across seeds: silhouette 0.3840 ± 0.0002, and the only model that can score new customers with `.predict()`).

## Customer personas (K-Means, k = 5)
| Cluster id | Persona | Customers | Avg Recency (days) | Avg Frequency | Avg Monetary | Share of revenue | Suggested action |
|---|---|---|---|---|---|---|---|
| 1 | **Champions** | 1,073 (20%) | 66 | 19.6 | £9,979 | ~73% | Exclusive loyalty / "Plus" programme, early access |
| 2 | **Loyal Customers** | 1,424 (27%) | 88 | 4.9 | £1,716 | ~17% | Upsell and bundles, tier rewards |
| 4 | **New / Promising** | 1,104 (21%) | 128 | 1.6 | £362 | ~3% | Second-purchase welcome journey with a 14-day 10% coupon |
| 0 | **At-Risk Customers** | 763 (14%) | 423 | 3.4 | £1,224 | ~6% | Win-back: 20% coupon expiring in 7 days |
| 3 | **Hibernating** | 986 (18%) | 544 | 1.2 | £242 | ~2% | One last reactivation email, then a low-frequency list |

Recency includes ~22 days between the last transaction in the data (9 Dec 2011) and the 31 Dec 2011 reference date.

## Screenshots
| | |
|---|---|
| ![Elbow and silhouette](images/10_kmeans_elbow_silhouette.png) | ![K-Means 3D](images/13_kmeans_3d.png) |
| ![Dendrogram](images/14_dendrogram.png) | ![k-NN distance plot](images/17_knn_distance_plot.png) |
| ![DBSCAN grid](images/18_dbscan_grid_heatmap.png) | ![Metric comparison](images/21_metric_comparison.png) |

An interactive 3D version of the K-Means clusters is in `kmeans_3d_interactive.html` (download and open in a browser).

## Repository contents
| File | Description |
|---|---|
| `CustomerSegmentation_UnsupervisedLearning.ipynb` | Fully executed notebook (Steps 1–7, all outputs and plots) |
| `rfm_scaler.pkl` | Fitted `StandardScaler` |
| `customer_segmentation_model.pkl` | Final K-Means model (k = 5) |
| `summary_report.md` | ~450-word summary and business interpretation |
| `requirements.txt` | Python dependencies |
| `images/` | Plots exported from the notebook |
| `kmeans_3d_interactive.html` | Interactive Plotly 3D plot |

## How to run
```bash
git clone https://github.com/<your-username>/customer-segmentation-unsupervised-learning.git
cd customer-segmentation-unsupervised-learning
pip install -r requirements.txt
```
1. Download `online_retail_II.xlsx` (UCI link above) and place it **next to the notebook**. A CSV version named `online_retail_II.csv` is also accepted and loads faster.
2. Run `jupyter notebook CustomerSegmentation_UnsupervisedLearning.ipynb` and choose **Kernel → Restart & Run All** (about 30 s once the data is loaded; reading the Excel file takes 1–2 min).

## Using the saved model
The notebook's `predict_segment()` applies the same preprocessing as training: cap, `log1p`, scale, then predict.
```python
import joblib, numpy as np, pandas as pd

scaler = joblib.load('rfm_scaler.pkl')
model = joblib.load('customer_segmentation_model.pkl')
CAPS = {'Recency': 1470.0, 'Frequency': 25.0, 'Monetary': 7851.12}   # Q3 + 3*IQR from training data
PERSONAS = {1: 'Champions', 2: 'Loyal Customers', 4: 'New / Promising Customers',
            0: 'At-Risk Customers', 3: 'Hibernating'}

def predict_segment(recency, frequency, monetary):
    r, f, m = min(recency, CAPS['Recency']), min(frequency, CAPS['Frequency']), min(monetary, CAPS['Monetary'])
    x = pd.DataFrame([[r, np.log1p(f), np.log1p(m)]], columns=['Recency', 'Frequency_log', 'Monetary_log'])
    label = int(model.predict(scaler.transform(x))[0])
    return label, PERSONAS[label]

print(predict_segment(29, 30, 18000))   # (1, 'Champions')
```
Cluster ids come from the notebook run with `random_state=42`. If you retrain, use the persona mapping printed in Step 7.

## Methodology (short)
1. **EDA & cleaning:** UK only, no null IDs, no returns or zero prices, `TotalPrice = Quantity × UnitPrice`. A strong November seasonal peak, and 24% of customers generate 80% of revenue.
2. **RFM:** reference date 2011-12-31, then IQR winsorisation (Q3 + 3×IQR), `log1p` on Frequency and Monetary, and `StandardScaler`.
3. **K-Means:** elbow + silhouette (k = 2–10), k = 5 chosen, 5-seed stability check.
4. **Agglomerative:** Ward dendrogram cut at distance 39 (4 clusters), compared with complete and average linkage.
5. **DBSCAN:** k-NN distance plot (eps ≈ 0.23), 5×4 grid search, best eps = 0.5 and min_samples = 5.
6. **Comparison:** silhouette, Davies-Bouldin and Calinski-Harabasz, plus a business recommendation.
7. **Deployment:** `joblib` pipeline and `predict_segment()`.

## License / credits
Dataset: Chen, D. (2012). *Online Retail II*, UCI Machine Learning Repository (CC BY 4.0).
