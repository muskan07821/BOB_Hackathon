import pandas as pd

df = pd.read_csv("dummy_transactions_updated.csv")

comparison = df[["user_id", "UEBA_flagged", "is_fraud_demo"]]

accuracy = (comparison["UEBA_flagged"] == comparison["is_fraud_demo"]).mean()
print("Accuracy of UEBA flags:", accuracy)

false_positives = comparison[(comparison["UEBA_flagged"] == 1) & (comparison["is_fraud_demo"] == 0)]
false_negatives = comparison[(comparison["UEBA_flagged"] == 0) & (comparison["is_fraud_demo"] == 1)]

print("False Positives:\n", false_positives)
print("False Negatives:\n", false_negatives)
