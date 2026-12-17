# Summary Report – Customer Segmentation with Unsupervised Learning

## 1. Business problem and dataset
The marketing team sends the same promotional email to every customer. We segment customers so each group receives a relevant offer, which should raise conversion and cut spam. Data: **Online Retail II** (UCI), about 1.07 million transactions from Dec 2009 to Dec 2011. After keeping only UK customers, dropping rows with no CustomerID, removing returns/cancellations (16,005 rows) and zero-price rows (46), **725,250 transactions from 5,350 customers** remained. The Pareto rule roughly holds: **24% of customers produce 80% of revenue**, and the top 1% alone produce 29%.

## 2. RFM features and preprocessing
For each customer: **Recency** = days from last purchase to 2011-12-31, **Frequency** = number of unique invoices, **Monetary** = total spend. The raw features are heavily skewed (skewness 0.9, 10.4 and 29.0). All three algorithms are distance-based, so we:
1. **Winsorised** at Q3 + 3×IQR (189 customers capped on Frequency, 327 on Monetary, none on Recency). No customer was dropped, so big buyers stay in.
2. Applied **log1p** to Frequency and Monetary (skewness fell to 0.64 and -0.14).
3. Applied **StandardScaler** so no feature dominates the distances.

## 3. Which algorithm performed best?
| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|
| **K-Means (k=5)** | 5 | **0.384** | **0.858** | **5,887** |
| Agglomerative (Ward) | 4 | 0.371 | 0.879 | 4,867 |
| DBSCAN (eps 0.5, min_samples 5) | 2 (+26 noise, 0.5%) | 0.334* | 1.027* | 3,121* |

*DBSCAN is scored on non-noise points only.

K-Means ranked first on all three metrics and is very stable (silhouette 0.3840 ± 0.0002 over five seeds). This matches business intuition: K-Means gives five actionable personas, while DBSCAN only splits "repeat" from "one-time" buyers. K-Means is also the only one of the three that can score a new customer directly, so it is the model we saved.

## 4. Customer segments (K-Means)
- **Champions (20% of customers, ~73% of revenue):** bought about 2 months ago, ~20 orders, ~£10k spend. Top VIPs.
- **Loyal Customers (27%, ~17%):** recent repeat buyers (~5 orders, ~£1.7k) and the best pool of future Champions.
- **New / Promising (21%, ~3%):** one or two small orders (~£360) in the last ~4 months. They need a second purchase.
- **At-Risk (14%, ~6%):** formerly 3-4 orders and ~£1.2k, but silent for over a year.
- **Hibernating (18%, ~2%):** a single small order (~£240), gone for about 1.5 years.

DBSCAN's 26 noise customers are a mix of 11 very large, few-order spenders (up to £168k in two orders), 10 tiny spenders and 5 mixed cases. They suit a key-account review rather than a mass campaign.

## 5. What next?
- **More features:** first-purchase date (tenure), product categories, return rates, coupon sensitivity, channel, city and delivery experience, and margin instead of revenue.
- **Semi-supervised refinement:** use campaign response data (opened, clicked, bought) to check and tune segments, for example by training a classifier on top of the clusters or using constrained clustering.
- **Real-time scoring API:** wrap `predict_segment()` in a small web service (for example FastAPI), re-score customers nightly, and monitor drift so the model is retrained when behaviour changes.
- **Validate on the company's own data:** this retailer is UK-based and wholesale-leaning with strong Christmas seasonality, and every action should be A/B-tested against the current mass mailing.
