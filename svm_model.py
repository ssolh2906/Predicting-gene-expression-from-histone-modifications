from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

# Histone matrix
hist_df = pd.read_csv(
    "data/histoneTssMatrix.cleaned.tab",
    sep="\t",
    comment="#",
    header = None
)

print("hist_df shape:", hist_df.shape)
df_z = hist_df.copy()

hist_range = [
    [0, 79],     # histone H3K4me1
    [80, 159],   # histone H3K4me3
    [160, 239],  # histone H3K27ac
    [240, 319],  # histone H3K27me3
]

for start, end in hist_range:
    cols = list(range(start, end + 1))
    scaler = StandardScaler().fit(hist_df.iloc[:, cols].values)
    df_z.iloc[:, cols] = scaler.transform(hist_df.iloc[:, cols].values)

# Sortedregions.bed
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
    comment = None
)

# replacing numbers with gene names
X = df_z.copy()
X.index = regions_df["name"].values

# Downloading read counts
counts_df = pd.read_csv(
    "data/gene_counts.txt",
    sep="\t",
    comment="#",
    header=0,
    index_col=0
)

#cleaning up chromosome name
y = counts_df[["Chr", "ENCFF572SPV.bam"]].copy()
y["Chr_trimmed"] = y["Chr"].str.split(";").str[0]

y.index = y.index.astype(str)   # gene names
y = y.rename(columns = {"ENCFF572SPV.bam": "count"})
y = y.drop("Chr", axis=1)

# creating X and Y dataframe for SVM
common = X.index.intersection(y.index)

X_aligned_df = X.loc[common]
y_aligned_df = y.loc[common]

# Create pseudo counts for gene expression
y_aligned_log_df = y_aligned_df.copy()
y_aligned_log_df["count"] = np.log2(y_aligned_df["count"] + 1)

# Feature engineering No.1
X_aligned_df["H3K4me1_core_mean"] = X_aligned_df.iloc[:,38:42].mean(axis=1)
X_aligned_df["H3K4me3_core_mean"] = X_aligned_df.iloc[:,118:122].mean(axis=1)
X_aligned_df["H3K27ac_core_mean"] = X_aligned_df.iloc[:,198:202].mean(axis=1)
X_aligned_df["H3K27me3_core_mean"] = X_aligned_df.iloc[:,278:282].mean(axis=1)

# Feature Engineering No.2
X_aligned_df["Actives_product"] = (X_aligned_df["H3K4me3_core_mean"] *X_aligned_df["H3K27ac_core_mean"])

# Feature engineering No.3
epsilon = 1e-6
X_aligned_df["r_a_ratio"] = (
    (X_aligned_df["H3K27me3_core_mean"] + epsilon) /
    (X_aligned_df["H3K4me3_core_mean"] + epsilon)
)
print(X_aligned_df)