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

print(counts_df.head)