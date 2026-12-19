import pandas as pd
import numpy as np
import time

# 1. Load Titanic dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
df = pd.read_csv(url)

print("ORIGINAL DATA")
print(df.head())

# 2. Inspect dataset
print("\nDataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# 3. Remove exact duplicate rows
df = df.drop_duplicates()

# 4. Correct numeric data types
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["fare"] = pd.to_numeric(df["fare"], errors="coerce")

# 5. Handle missing values
df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# Select useful columns
df = df[["survived", "pclass", "sex", "age", "fare", "embarked"]].copy()

print("\nCLEANED DATA")
print(df.head())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 6. Filter data
filtered = df[df["age"] > 30]

print("\nPassengers Older Than 30:")
print(filtered.head())

# 7. Sort data
sorted_data = df.sort_values(by="fare", ascending=False)

print("\nHighest Fares:")
print(sorted_data.head())

# 8. Group and aggregate
summary = df.groupby("pclass").agg(
    passenger_count=("survived", "count"),
    average_age=("age", "mean"),
    average_fare=("fare", "mean"),
    survival_rate=("survived", "mean")
)

print("\nCLASS-WISE SUMMARY")
print(summary.round(2))

# 9. NumPy vectorised calculation
fares = df["fare"].to_numpy()

start = time.perf_counter()
numpy_result = fares * 1.10
numpy_time = time.perf_counter() - start

# 10. Equivalent Python loop
fare_list = fares.tolist()

start = time.perf_counter()
loop_result = []

for fare in fare_list:
    loop_result.append(fare * 1.10)

loop_time = time.perf_counter() - start

# 11. Compare results
print("\nPERFORMANCE COMPARISON")
print("NumPy time:", numpy_time, "seconds")
print("Python loop time:", loop_time, "seconds")
print("Results match:", np.allclose(numpy_result, loop_result))

# 12. Save cleaned data
df.to_csv("cleaned_titanic.csv", index=False)
summary.to_csv("class_summary.csv")

print("\nFiles saved successfully!")