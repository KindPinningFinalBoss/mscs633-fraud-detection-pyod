# Credit Card Fraud Detection with a PyOD AutoEncoder

Hands-On Assignment 4 — **MSCS-633-M50 Advance Artificial Intelligence**
Samrat Kafle · University of the Cumberlands

An unsupervised deep learning experiment: a [PyOD](https://pyod.readthedocs.io/)
`AutoEncoder` is trained on anonymized credit card transactions and used to flag
fraud as an anomaly. The model never sees the `Class` label during training. It
learns to compress and rebuild ordinary transactions, so a transaction it
rebuilds badly — a high **reconstruction error** — is one that does not look like
the data it was trained on. The labels are used only at the end, to score how
well that assumption held.

## Results

Trained on 199,364 transactions, evaluated on a held-out 85,443 (148 of them fraud).

| Metric | Value |
|---|---|
| ROC AUC | **0.9533** |
| Average precision (PR AUC) | 0.1808 |
| Precision@148 (top 148 alerts) | **27.70%** — 41 of 148 are genuine fraud |
| Mean reconstruction error, legitimate | 4.08 |
| Mean reconstruction error, fraudulent | 20.03 (**4.9× worse**) |

Fraudulent transactions reconstruct about five times worse than ordinary ones,
which is exactly the signal the autoencoder is supposed to produce.

Accuracy is deliberately not reported as a headline number. Fraud is 0.173% of
the data, so a model that answered "not fraud" every single time would still be
99.827% accurate while catching nothing.

![experiment output](experiment_output.png)

## Dataset

**Credit Card Fraud Detection**, Machine Learning Group, Université Libre de
Bruxelles — 284,807 transactions made by European cardholders over two days in
September 2013, of which 492 (0.173%) are fraudulent.

Features `V1`–`V28` are principal components; the original features were never
published, for cardholder privacy. Only `Time` and `Amount` are in original units.

The CSV is not committed here (it is ~144 MB, past GitHub's file size limit).
Download it from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and drop
`creditcard.csv` next to the script.

## Running it

```bash
pip install -r requirements.txt
python fraud_detection_autoencoder.py            # expects ./creditcard.csv
python fraud_detection_autoencoder.py /path/to/creditcard.csv
```

Takes roughly two minutes on CPU. Everything is seeded with `random_state=42`,
so repeated runs give the same numbers.

## What the script does

1. **Load** the CSV and report the class imbalance.
2. **Preprocess** — drop `Time` (it is just seconds elapsed and carries no fraud
   signal), take `log1p(Amount)` to pull in the long tail of large purchases, and
   scale with `RobustScaler`, fit on the training split only so nothing leaks.
3. **Train** the PyOD `AutoEncoder` (29 → 20 → 10 → 29, 25 epochs) with no labels.
4. **Evaluate** on the held-out split: ROC AUC, average precision, confusion
   matrix, and precision@N — how many real frauds an analyst would find if they
   could only review the N most suspicious transactions.
5. **Compare** reconstruction error between the two classes.
6. **Plot** the error distributions, ROC curve and precision-recall curve to
   `experiment_output.png`.

## Notes on tuning

Two preprocessing choices mattered far more than the network architecture:

- Swapping `StandardScaler` for `RobustScaler` moved precision@148 from **6.8%
  to 21%**. A handful of extreme but legitimate transactions drag the mean and
  standard deviation around, which squashes everything else into a narrow band.
  Centring on the median and dividing by the interquartile range avoids that.
- Dropping `Time` and taking the log of `Amount` lifted ROC AUC from 0.936 to
  0.950.

Widening the bottleneck from `[16, 8]` to `[20, 10]` then took precision@148 to
27.7%. Going deeper (`[24, 12, 6]`) made things worse.

## Files

| File | Purpose |
|---|---|
| `fraud_detection_autoencoder.py` | The experiment |
| `requirements.txt` | Manifest / dependencies |
| `results-output.txt` | Full console output from the run |
| `experiment_output.png` | Generated figure |

## Limitations

- `contamination` is set from the known fraud rate. In a real deployment you
  would not know it, and would set the threshold from how many alerts a review
  team can actually work through in a day.
- One dataset, from 2013, two days, one region. Fraud patterns move.
- The features are already PCA components, so there is no way to explain an
  alert in business terms — you cannot tell an analyst *why* a transaction
  looked odd. For a production system that explainability gap matters.

## References

Machine Learning Group, Université Libre de Bruxelles. *Credit card fraud
detection* [Data set]. Kaggle.
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Zhao, Y., Nasrullah, Z., & Li, Z. (2019). PyOD: A Python toolbox for scalable
outlier detection. *Journal of Machine Learning Research, 20*(96), 1–7.
https://jmlr.org/papers/v20/19-011.html
