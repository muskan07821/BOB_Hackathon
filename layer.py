import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Load updated CSV from UEBA step
df = pd.read_csv("dummy_transactions_updated.csv")

# Prepare features for the CAI layer
# You can include numerical encoding for categorical variables
df["device_unknown"] = df["device_id"].apply(lambda x: 1 if str(x).startswith("unknown_device_") else 0)
df["foreign_location"] = df.apply(lambda row: 1 if row["location"] != row["home_city"] else 0, axis=1)

features = ["ueba_score", "amount", "is_night", "device_unknown", "foreign_location"]
X = df[features]
y = df["is_fraud_demo"]

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Predict
df["CAI_flagged"] = clf.predict(X)

# Evaluate
accuracy = (df["CAI_flagged"] == df["is_fraud_demo"]).mean()
print("CAI Layer Accuracy:", accuracy)

false_positives = df[(df["CAI_flagged"] == 1) & (df["is_fraud_demo"] == 0)]
false_negatives = df[(df["CAI_flagged"] == 0) & (df["is_fraud_demo"] == 1)]

print("False Positives:\n", false_positives)
print("False Negatives:\n", false_negatives)

# Save updated CSV
df.to_csv("dummy_transactions_CAI.csv", index=False)
