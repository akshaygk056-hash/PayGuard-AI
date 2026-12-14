
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Fraud distribution
print("Fraud percentage:")
print(df["Class"].value_counts(normalize=True) * 100)

# Transaction amount statistics
print("\nTransaction amount statistics:")
print(df["Amount"].describe())

# Fraud vs legitimate amount
print("\nAverage transaction amount:")
print(df.groupby("Class")["Amount"].mean())

# Plot class distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Class")
plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("reports/class_distribution.png")
plt.show()

print("\nAnalysis completed!")
