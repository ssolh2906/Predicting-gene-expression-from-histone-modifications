# Training with Random Forest (tree ensemble, gives feature_importances_ for the histone-mark story)
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import pearsonr
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

import pickle


# Load Histone matrix
hist_df = pd.read_csv(
    "data/histoneTssMatrix.cleaned.tab",
    sep="\t",
    comment="#",
    header=None
)

print("hist_df shape:", hist_df.shape)
df_z = hist_df.copy()

hist_range = [
    [0, 79],  # histone H3K4me1
    [80, 159],  # histone H3K4me3
    [160, 239],  # histone H3K27ac
    [240, 319],  # histone H3K27me3
]

# X scaling (Normalization)
for start, end in hist_range:
    cols = list(range(start, end + 1))
    scaler = StandardScaler().fit(hist_df.iloc[:, cols].values)
    df_z.iloc[:, cols] = scaler.transform(hist_df.iloc[:, cols].values)

# Load Sortedregions.bed: Map gene names
regions_df = pd.read_csv(
    "data/sortedregions.bed",
    sep="\t",
    header=None,
    names=[
        "chrom", "start", "end", "name", "score",
        "strand", "thickStart", "thickEnd",
        "itemRGB", "blockCount", "blockSizes",
        "blockStart", "deepTools_group"
    ],
    skiprows=1,
    comment=None
)

# replacing index with gene names
X = df_z.copy()
X.index = regions_df["name"].values

# Downloading read counts (RNA expression data)
counts_df = pd.read_csv(
    "data/gene_counts.txt",
    sep="\t",
    comment="#",
    header=0,
    index_col=0
)

# cleaning up chromosome name
y = counts_df[["Chr", "ENCFF572SPV.bam"]].copy()
y["Chr_trimmed"] = y["Chr"].str.split(";").str[0]

y.index = y.index.astype(str)  # gene names
y = y.rename(columns={"ENCFF572SPV.bam": "count"})
y = y.drop("Chr", axis=1)

# creating X and Y dataframe
common = X.index.intersection(y.index)

# Align X and y based on common gene names
X_aligned_df = X.loc[common]
y_aligned_df = y.loc[common]

# Create pseudo counts for gene expression
y_aligned_log_df = y_aligned_df.copy()
y_aligned_log_df["count"] = np.log2(y_aligned_df["count"] + 1)

# Y scaling (Normalization)
y_scaler = StandardScaler()
y_aligned_log_df["count"] = y_scaler.fit_transform(
    y_aligned_log_df[["count"]]
)

# Feature engineering No.1
X_aligned_df["H3K4me1_core_mean"] = X_aligned_df.iloc[:, 38:42].mean(axis=1)
X_aligned_df["H3K4me3_core_mean"] = X_aligned_df.iloc[:, 118:122].mean(axis=1)
X_aligned_df["H3K27ac_core_mean"] = X_aligned_df.iloc[:, 198:202].mean(axis=1)
X_aligned_df["H3K27me3_core_mean"] = X_aligned_df.iloc[:, 278:282].mean(axis=1)

# Feature Engineering No.2
X_aligned_df["Actives_product"] = (X_aligned_df["H3K4me3_core_mean"] * X_aligned_df["H3K27ac_core_mean"])

# Feature engineering No.3
epsilon = 1e-6
X_aligned_df["r_a_ratio"] = (
        (X_aligned_df["H3K27me3_core_mean"] + epsilon) /
        (X_aligned_df["H3K4me3_core_mean"] + epsilon)
)

# split data into training and testing
groups = y_aligned_log_df.loc[X_aligned_df.index, "Chr_trimmed"]

y_series = y_aligned_log_df.loc[X_aligned_df.index, "count"]
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X_aligned_df, y_series, groups))
X_train = X_aligned_df.iloc[train_idx]
X_test = X_aligned_df.iloc[test_idx]

y_train = y_series.iloc[train_idx]
y_test = y_series.iloc[test_idx]

# Model training
X_train.columns = X_train.columns.astype(str)
X_test.columns = X_test.columns.astype(str)

rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42).fit(X_train, y_train)
y_pred = rf.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", mae)
r2 = r2_score(y_test, y_pred)
print(f"R-squared score: {r2}")
pearson_coeff = pearsonr(y_test, y_pred)
print(f"Pearson correlation coefficient: {pearson_coeff[0]}")

with open('result/rf_model.pkl', 'wb') as f:
    pickle.dump(rf, f)

results = {
    "mae": mae,
    "r2": r2,
    "pearson": pearson_coeff[0],
    "y_test": y_test.tolist(),
    "y_pred": y_pred.tolist(),
    # feature_importances_ lines up positionally with X_train.columns
    "feature_names": X_train.columns.tolist(),
    "feature_importances": rf.feature_importances_.tolist(),
}

with open('result/rf_test_result.pkl', 'wb') as f:
    pickle.dump(results, f)
