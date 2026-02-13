# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Load the Iris dataset from seaborn
iris = sns.load_dataset('iris')

# Step 2: Inspect the dataset
# Check the first few rows
print("First five rows of the dataset:")
print(iris.head())

# Check for missing values
print("\nMissing values in the dataset:")
print(iris.isnull().sum())

# Step 3: Basic EDA - Descriptive statistics
print("\nDescriptive statistics:")
print(iris.describe())

# Step 4: Handling missing values
# For demonstration purposes, let's assume some values are missing and handle them
# (Since Iris dataset doesn't have missing values, we artificially add some missing values)

# Introducing missing values in a copy of the dataset
iris_with_missing = iris.copy()
iris_with_missing.iloc[2:5, 0] = None  # Add missing values in 'sepal_length'

# Handling missing values by filling them with the mean of the column
iris_with_missing['sepal_length'].fillna(iris_with_missing['sepal_length'].mean(), inplace=True)

print("\nDataset after filling missing values in 'sepal_length':")
print(iris_with_missing.head())

# Step 5: Visualizing relationships between features
# Pairplot to visualize relationships between all features, colored by species
print("\nVisualizing relationships between features (pairplot):")
sns.pairplot(iris, hue='species')
plt.show()

# Correlation heatmap
print("\nCorrelation heatmap of numerical features:")
corr_matrix = iris.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()
data = pd.DataFrame(iris.data, columns=iris.feature_names)
data['species'] = iris.target

# Convert target numbers to species names
data['species'] = data['species'].map({
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica'
})

# -----------------------
# Basic EDA
# -----------------------

print("First 5 rows:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())

print("\nSummary statistics:")
print(data.describe())

# -----------------------
# Handle Missing Values (Example)
# -----------------------
# If any missing values existed:
data.fillna(data.mean(numeric_only=True), inplace=True)

# -----------------------
# Visualization
# -----------------------

# Pairplot
sns.pairplot(data, hue='species')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix - Iris")
plt.show()
