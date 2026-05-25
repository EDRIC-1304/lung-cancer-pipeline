# SCRIPT 8
import pandas as pd

# load metadata
df = pd.read_csv("./metadata.csv")

# remove rows without malignancy
df = df.dropna(subset=["malignancy"])

# convert malignancy to numeric
df["malignancy"] = pd.to_numeric(df["malignancy"])

# average malignancy per nodule
grouped = (
    df.groupby(["xml_file", "nodule_id"])
    .agg({
        "malignancy": "mean",
        "x_min": "mean",
        "x_max": "mean",
        "y_min": "mean",
        "y_max": "mean"
    })
    .reset_index()
)

# assign labels
def assign_label(score):

    if score <= 2:
        return "benign"

    elif score >= 4:
        return "malignant"

    else:
        return "uncertain"

grouped["label"] = grouped["malignancy"].apply(assign_label)

# optional: remove uncertain
filtered = grouped[grouped["label"] != "uncertain"]

# save outputs
grouped.to_csv("./all_classification_labels.csv", index=False)

filtered.to_csv("./filtered_classification_labels.csv", index=False)

print("\n===== SUMMARY =====")

print(f"Total nodules: {len(grouped)}")

print("\nLabel distribution:")
print(filtered["label"].value_counts())

print("\nSaved:")
print(" - all_classification_labels.csv")
print(" - filtered_classification_labels.csv")