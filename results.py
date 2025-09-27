import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Load the updated CSV
df = pd.read_csv("dummy_transactions_CAI.csv")

# Confusion matrices
ueba_cm = confusion_matrix(df["is_fraud_demo"], df["UEBA_flagged"])
cai_cm = confusion_matrix(df["is_fraud_demo"], df["CAI_flagged"])

sns.heatmap(ueba_cm, annot=True, fmt="d")
plt.title("UEBA Confusion Matrix")
plt.show()

sns.heatmap(cai_cm, annot=True, fmt="d")
plt.title("CAI Confusion Matrix")
plt.show()

# Bar chart comparison
df[["UEBA_flagged","CAI_flagged"]].sum().plot(kind="bar", title="Flagged Transactions Comparison")
plt.show()
