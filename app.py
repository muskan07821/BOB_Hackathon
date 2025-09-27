import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# --- Load data ---
df = pd.read_csv("dummy_transactions_CAI.csv")

st.title("Fraud Detection Prototype: UEBA + CAI")

# --- Sidebar filters ---
st.sidebar.header("Filters")
show_suspicious = st.sidebar.checkbox("Show Suspicious Transactions")
layer_choice = st.sidebar.selectbox("Select Layer to View:", ["UEBA", "CAI"])

# --- Display metrics ---
st.subheader("Metrics")
ueba_accuracy = (df["UEBA_flagged"] == df["is_fraud_demo"]).mean()
cai_accuracy = (df["CAI_flagged"] == df["is_fraud_demo"]).mean()

st.metric("UEBA Accuracy", f"{ueba_accuracy:.4f}")
st.metric("CAI Accuracy", f"{cai_accuracy:.4f}")
st.write(f"Total UEBA flagged: {df['UEBA_flagged'].sum()}")
st.write(f"Total CAI flagged: {df['CAI_flagged'].sum()}")

# --- Show confusion matrix ---
st.subheader("Confusion Matrix")
if layer_choice == "UEBA":
    cm = confusion_matrix(df["is_fraud_demo"], df["UEBA_flagged"])
    st.write("UEBA Confusion Matrix")
else:
    cm = confusion_matrix(df["is_fraud_demo"], df["CAI_flagged"])
    st.write("CAI Confusion Matrix")

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", ax=ax)
st.pyplot(fig)

# --- Show suspicious transactions ---
if show_suspicious:
    st.subheader("Suspicious Transactions")
    if layer_choice == "UEBA":
        suspicious = df[df["UEBA_flagged"] == 1]
    else:
        suspicious = df[df["CAI_flagged"] == 1]
    st.dataframe(suspicious)

# --- Flagged transactions bar chart ---
st.subheader("Flagged Transactions Comparison")
fig2, ax2 = plt.subplots()
df[["UEBA_flagged","CAI_flagged"]].sum().plot(kind="bar", ax=ax2)
st.pyplot(fig2)
