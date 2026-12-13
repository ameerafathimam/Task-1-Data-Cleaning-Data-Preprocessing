# ==========================================
# INTERNSHIP TASK 1
# DATA CLEANING AND PREPROCESSING
# ==========================================

# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Load the dataset

df = pd.read_csv("data/Titanic.csv")

print("FIRST 5 ROWS:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nDATASET INFORMATION:")
df.info()

# 3. Check missing values

print("\nMISSING VALUES BEFORE CLEANING:")
print(df.isnull().sum())

# 4. Handle missing values

# Fill Age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Fill Fare with median
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Drop Cabin because it contains many missing values
df.drop(columns=["Cabin"], inplace=True)

print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

# 5. Convert categorical data into numerical data

# Convert Sex into numbers
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# One-hot encode Embarked
df = pd.get_dummies(df, columns=["Embarked"], dtype=int)

print("\nDATA AFTER ENCODING:")
print(df.head())

# 6. Detect and remove outliers using IQR method

plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outliers Before Removal")
plt.savefig("outputs/fare_before.png")
plt.show()

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nOUTLIER LIMITS:")
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)

# Remove Fare outliers
df = df[(df["Fare"] >= lower_limit) &
        (df["Fare"] <= upper_limit)]

print("\nDATA SHAPE AFTER OUTLIER REMOVAL:")
print(df.shape)

plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outliers After Removal")
plt.savefig("outputs/fare_after.png")
plt.show()

# 7. Standardization

numeric_columns = ["Age", "Fare", "SibSp", "Parch", "Pclass"]

for column in numeric_columns:
    mean = df[column].mean()
    std = df[column].std()

    if std != 0:
        df[column] = (df[column] - mean) / std

print("\nDATA AFTER STANDARDIZATION:")
print(df.head())

# 8. Final verification

print("\nFINAL DATASET INFORMATION:")
df.info()

print("\nFINAL MISSING VALUES:")
print(df.isnull().sum())

# 9. Save cleaned dataset

df.to_csv("outputs/titanic_cleaned.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")