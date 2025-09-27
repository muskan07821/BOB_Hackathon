import pandas as pd

# Load the dummy dataset
df = pd.read_csv("dummy_transactions.csv")

# Build a baseline: average spend per user
user_avg = df.groupby("user_id")["amount"].mean().to_dict()

# Function to calculate UEBA risk score
def ueba_score(row):
    score = 0
    # Rule 1: New/unknown device
    if str(row["device_id"]).startswith("unknown_device_"):
        score += 2
    # Rule 2: Foreign location (not equal to home city and not in India cities)
    indian_cities = ["Delhi","Mumbai","Bengaluru","Kolkata","Chennai","Hyderabad","Pune","Jaipur","Lucknow","Ahmedabad"]
    if row["location"] != row["home_city"] and row["location"] not in indian_cities:
        score += 2
    # Rule 3: Amount >> user’s average
    avg = user_avg.get(row["user_id"], 1)
    if row["amount"] > avg * 8:       # way too high
        score += 3
    elif row["amount"] > avg * 4:     # moderately high
        score += 2
    # Rule 4: Night transactions
    if row["is_night"] == 1:
        score += 1
    return score

# Apply scoring
df["ueba_score"] = df.apply(ueba_score, axis=1)

# Flag if UEBA score ≥ 4
df["UEBA_flagged"] = df["ueba_score"].apply(lambda x: 1 if x >= 4 else 0)

# Show a few suspicious cases
suspicious = df[df["UEBA_flagged"] == 1].head(20)
print(suspicious)

# Save the updated DataFrame to a new CSV
df.to_csv("dummy_transactions_updated.csv", index=False)
