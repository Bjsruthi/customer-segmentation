# Customer Segmentation and Sales Insight

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==============================
# Step 1: Load Dataset
# ==============================
print("Loading dataset...")
df = pd.read_csv(r"C:\Users\Admin\Documents\ML Dataset\data.csv", encoding="latin1")

print("\n--- Basic Info ---")
print(df.info())

print("\n--- Rows sample ---")
print(df.head())

print("\n--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n--- Missing Values per Column ---")
print(df.isnull().sum())

print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

print("\n--- Unique Value Counts ---")
for col in ['InvoiceNo', 'StockCode', 'Description', 'CustomerID', 'Country']:
    if col in df.columns:
        print(f"{col}: {df[col].nunique()} unique values")

print("\n--- Descriptive Statistics (Numeric Columns) ---")
print(df.describe().T)
# ==============================
# Step 2: Data Cleaning
# ==============================
print("Cleaning data...")

# Drop missing CustomerID
# Remove the cancelled orders, Remove negative values
# Change date time info into datetime obj
# Addition of TotalPrice column

df = df.dropna(subset=['CustomerID'])
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

print("Cleaned Shape:", df.shape)

# ==============================
# Step 3: Exploratory Data Analysis
# ==============================
print("Performing EDA...")

# Monthly Revenue Trend
df['InvoiceMonth'] = df['InvoiceDate'].dt.to_period('M')
monthly_sales = df.groupby('InvoiceMonth')['TotalPrice'].sum()

plt.figure(figsize=(12, 5))
monthly_sales.plot(kind='line', marker='o')
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.grid(True)
plt.tight_layout()
plt.savefig("monthly_revenue.png")
plt.close()
print("Monthly Revenue Visualization is saved.")

# Top 10 Products
top_products = df.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 5))
top_products.plot(kind='bar')
plt.title("Top 10 Products by Revenue")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig("top_products.png")
plt.close()
print("Top 10 Products Visualization is saved.")

# ==============================
# Step 4: Customer Segmentation (RFM + KMeans)
# ==============================
print("Performing RFM and KMeans clustering...")
latest_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (latest_date - x.max()).days,  # Recency
    'InvoiceNo': 'count',                                   # Frequency
    'TotalPrice': 'sum'                                     # Monetary
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])

# KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

print("Cluster Summary:")
print(rfm.groupby('Cluster').mean())

# Cluster Visualization
sns.countplot(x='Cluster', data=rfm)
plt.title("Customer Segments Distribution")
plt.savefig("customer_segments.png")
plt.close()
print("Customer Segmentation visualization is saved.")

# ==============================
# Step 5: Export Results
# ==============================
print("Exporting CSV files...")

rfm.to_csv("customer_segments.csv", index=False)
df.to_csv("cleaned_transactions.csv", index=False)

print("Project completed successfully!")
print("Files saved: customer_segments.csv, cleaned_transactions.csv")
print("EDA plots saved: monthly_revenue.png, top_products.png, customer_segments.png")
