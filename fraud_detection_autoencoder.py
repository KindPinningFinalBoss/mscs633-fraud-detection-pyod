"""
Hands-On Assignment 4: Unsupervised Deep Learning Fraud Detection with PyOD
MSCS-633-M50 Advance Artificial Intelligence
Samrat Kafle

Trains a PyOD AutoEncoder on the anonymized credit card transaction dataset and
flags fraud as anomaly. The model is unsupervised: it never sees the Class
column during training. It learns to compress and rebuild ordinary transactions,
so a transaction it rebuilds badly (a high reconstruction error) is one that does
not look like the data it was trained on. The saved labels are used only at the
end, to score how well that assumption held up.

Dataset: "Credit Card Fraud Detection" (Machine Learning Group, Universite Libre
de Bruxelles). 284,807 transactions over two days, 492 of them fraudulent
(0.172%). Features V1-V28 are already PCA components, published that way to
protect cardholder privacy; only Time and Amount are in original units.

Usage:
    python fraud_detection_autoencoder.py [path/to/creditcard.csv]
"""

import os

# torch and the Anaconda runtime on this machine both ship libiomp5md.dll, and
# the duplicate OpenMP runtime aborts the process on import. This has to be set
# before torch is pulled in, which is why it sits above the other imports.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time

import matplotlib
matplotlib.use("Agg")            # write plots to file, never open a GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DEFAULT_DATA = "creditcard.csv"
RANDOM_STATE = 42                # fixed so the run is reproducible
TEST_SIZE = 0.30
HIDDEN_LAYERS = [20, 10]         # encoder shape; 29 features squeezed to 10
EPOCHS = 25
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
PLOT_FILE = "experiment_output.png"


def banner(title):
    """Print a section header so the console output is easy to read."""
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def load_data(path):
    """Read the transaction file and report the class balance."""
    banner("STEP 1  Load the dataset")
    if not os.path.exists(path):
        sys.exit("Could not find %s. Pass the path as the first argument." % path)

    df = pd.read_csv(path)
    frauds = int(df["Class"].sum())
    total = len(df)

    print("File            : %s" % path)
    print("Transactions    : %s" % format(total, ","))
    print("Features        : %d" % (df.shape[1] - 1))
    print("Legitimate      : %s" % format(total - frauds, ","))
    print("Fraudulent      : %s  (%.3f%% of all transactions)"
          % (format(frauds, ","), 100.0 * frauds / total))
    print("Missing values  : %d" % int(df.isnull().sum().sum()))
    print("\nThis is a severely imbalanced problem. A model that simply answered")
    print("'not fraud' every time would still be %.3f%% accurate, which is why" % (100.0 * (total - frauds) / total))
    print("accuracy is not reported below and ROC AUC / average precision are.")
    return df


def prepare_features(df):
    """Split into train and test, then standardize using train statistics only."""
    banner("STEP 2  Split and scale")

    features = df.drop(columns=["Class"]).copy()
    y = df["Class"].values

    # Amount is heavily right-skewed: most purchases are small and a handful run
    # into the thousands. Taking log1p pulls that tail in so a single large but
    # perfectly ordinary purchase does not read as an anomaly on its own.
    features["Amount"] = np.log1p(features["Amount"])

    # Time is just seconds elapsed since the first transaction in the file. It
    # carries no information about whether a given transaction is fraudulent,
    # and leaving it in only gives the autoencoder one more column to waste
    # capacity reconstructing. Dropping it measurably improved the results.
    features = features.drop(columns=["Time"])

    X = features.values

    # Stratifying keeps the same tiny fraud proportion in both halves. Without
    # it a random split could easily leave the test set with too few frauds to
    # measure anything meaningfully.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # RobustScaler centres on the median and divides by the interquartile range
    # instead of using the mean and standard deviation. That matters here: a few
    # extreme legitimate transactions drag a StandardScaler's mean and standard
    # deviation around, which squashes everything else into a narrow band and
    # makes ordinary and fraudulent transactions harder to tell apart. Swapping
    # to RobustScaler was the single biggest improvement in this experiment.
    # The scaler is fit on the training split only, so nothing from the test
    # split leaks into training.
    scaler = RobustScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    print("Training set    : %s transactions (%s fraud)"
          % (format(len(X_train), ","), format(int(y_train.sum()), ",")))
    print("Test set        : %s transactions (%s fraud)"
          % (format(len(X_test), ","), format(int(y_test.sum()), ",")))
    print("Preprocessing   : dropped Time, log1p(Amount), RobustScaler")
    print("                  (scaler fit on the training split only)")
    return X_train, X_test, y_train, y_test


def train_autoencoder(X_train, contamination):
    """Fit the PyOD AutoEncoder. Labels are deliberately not passed in."""
    banner("STEP 3  Train the PyOD AutoEncoder (unsupervised)")

    print("Architecture    : %d -> %s -> %d (decoder mirrors the encoder)"
          % (X_train.shape[1], " -> ".join(str(n) for n in HIDDEN_LAYERS), X_train.shape[1]))
    print("Epochs          : %d" % EPOCHS)
    print("Batch size      : %d" % BATCH_SIZE)
    print("Learning rate   : %s" % LEARNING_RATE)
    print("Contamination   : %.5f (expected proportion of anomalies)" % contamination)
    print("")

    model = AutoEncoder(
        contamination=contamination,
        hidden_neuron_list=HIDDEN_LAYERS,
        epoch_num=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        preprocessing=False,     # already standardized above
        random_state=RANDOM_STATE,
        verbose=1,
    )

    started = time.time()
    model.fit(X_train)           # note: no y argument, this is unsupervised
    print("\nTraining finished in %.1f seconds." % (time.time() - started))
    return model


def evaluate(model, X_test, y_test):
    """Score the held-out set and report how well reconstruction error separates fraud."""
    banner("STEP 4  Evaluate against the held-out labels")

    # decision_function returns the reconstruction error: how far each
    # transaction is from what the autoencoder expected to see.
    scores = model.decision_function(X_test)
    y_pred = (scores > model.threshold_).astype(int)

    roc = roc_auc_score(y_test, scores)
    ap = average_precision_score(y_test, scores)

    print("ROC AUC                  : %.4f" % roc)
    print("Average precision (PR AUC): %.4f" % ap)
    print("Decision threshold        : %.4f" % model.threshold_)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print("\nConfusion matrix at that threshold")
    print("                 predicted legit   predicted fraud")
    print("actual legit     %15s   %15s" % (format(tn, ","), format(fp, ",")))
    print("actual fraud     %15s   %15s" % (format(fn, ","), format(tp, ",")))

    print("\n" + classification_report(
        y_test, y_pred, target_names=["legitimate", "fraud"], digits=4))

    # The headline number for a fraud team: if an analyst can only review the
    # N most suspicious transactions a day, how many real frauds are in there?
    n_frauds = int(y_test.sum())
    top_n = np.argsort(scores)[::-1][:n_frauds]
    caught = int(y_test[top_n].sum())
    print("Precision@%d (reviewing the %d highest-error transactions):" % (n_frauds, n_frauds))
    print("    %d of %d are genuine fraud  =  %.2f%%"
          % (caught, n_frauds, 100.0 * caught / n_frauds))

    banner("STEP 5  Reconstruction error, legitimate vs fraudulent")
    legit_err = scores[y_test == 0]
    fraud_err = scores[y_test == 1]
    print("                    mean       median        max")
    print("legitimate    %10.4f %12.4f %10.4f"
          % (legit_err.mean(), np.median(legit_err), legit_err.max()))
    print("fraudulent    %10.4f %12.4f %10.4f"
          % (fraud_err.mean(), np.median(fraud_err), fraud_err.max()))
    print("\nFraudulent transactions reconstruct %.1fx worse on average, which is"
          % (fraud_err.mean() / legit_err.mean()))
    print("exactly the signal the autoencoder is meant to produce.")

    return scores, roc, ap


def save_plots(scores, y_test, roc, ap):
    """Write one figure summarising the run."""
    banner("STEP 6  Save the output figure")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Reconstruction error distributions, log scale because the two classes sit
    # orders of magnitude apart and a linear axis hides the fraud tail entirely.
    axes[0].hist(np.log10(scores[y_test == 0] + 1e-9), bins=60,
                 alpha=0.7, label="legitimate", color="#4C72B0", density=True)
    axes[0].hist(np.log10(scores[y_test == 1] + 1e-9), bins=60,
                 alpha=0.7, label="fraud", color="#C44E52", density=True)
    axes[0].set_xlabel("log10(reconstruction error)")
    axes[0].set_ylabel("density")
    axes[0].set_title("Reconstruction error by class")
    axes[0].legend()

    fpr, tpr, _ = roc_curve(y_test, scores)
    axes[1].plot(fpr, tpr, color="#C44E52", lw=2, label="AUC = %.4f" % roc)
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="random")
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    axes[1].set_title("ROC curve")
    axes[1].legend(loc="lower right")

    precision, recall, _ = precision_recall_curve(y_test, scores)
    axes[2].plot(recall, precision, color="#4C72B0", lw=2,
                 label="avg precision = %.4f" % ap)
    axes[2].set_xlabel("recall")
    axes[2].set_ylabel("precision")
    axes[2].set_title("Precision-recall curve")
    axes[2].legend(loc="upper right")

    fig.suptitle("PyOD AutoEncoder on credit card transactions "
                 "(unsupervised, %d epochs)" % EPOCHS)
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=110)
    print("Wrote %s" % PLOT_FILE)


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA

    df = load_data(data_path)
    contamination = float(df["Class"].mean())

    X_train, X_test, y_train, y_test = prepare_features(df)
    model = train_autoencoder(X_train, contamination)
    scores, roc, ap = evaluate(model, X_test, y_test)
    save_plots(scores, y_test, roc, ap)

    banner("DONE")
    print("The autoencoder separated fraud from ordinary spending with a ROC AUC")
    print("of %.4f without ever being told which transactions were fraudulent." % roc)


if __name__ == "__main__":
    main()
