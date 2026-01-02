import pandas as pd

# Load CSVs
df_real = pd.read_csv(r"news\True.csv")
df_fake = pd.read_csv(r"news\Fake.csv")

# Assign labels: 1 for real, 0 for fake
df_real["label"] = 1
df_fake["label"] = 0

# Optional: combine title + text if dataset has title
if "title" in df_real.columns:
    df_real["text"] = df_real["title"] + " " + df_real["text"]
if "title" in df_fake.columns:
    df_fake["text"] = df_fake["title"] + " " + df_fake["text"]

# Keep only text and label columns
df_real = df_real[["text", "label"]]
df_fake = df_fake[["text", "label"]]

# Combine both datasets
df = pd.concat([df_real, df_fake], ignore_index=True)

# Save as news.csv
df.to_csv(r"news\news.csv", index=False)

print("news.csv created successfully!")
print("Dataset shape:", df.shape)
print(df.head())
