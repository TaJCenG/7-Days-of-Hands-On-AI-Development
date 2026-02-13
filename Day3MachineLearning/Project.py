#House price prediction
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 1-Load dataset
data = pd.read_csv("housing.csv")
data = data.dropna()
print(data.head())
print(data.info())

#2-Data preprocessing
# Summary statistics
print(data.describe())
# Check missing values
print(data.isnull().sum())
# Correlation heatmap
plt.figure(figsize=(6,4))
sns.heatmap(data[['total_rooms', 'total_bedrooms', 'population', 'households']].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

#3-Feature selection
# Features (independent variables)
x = data[['total_rooms']]
y = data['total_bedrooms']

#4-Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print("Training set size:", X_train.shape[0])
print("Testing set size:", X_test.shape[0])

#5-Train model
model = LinearRegression()
model.fit(X_train, y_train)

#6-Evaluate model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

#7-Visualize results
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.show()

#8-coefficients
coefficients = pd.DataFrame({
    "Feature": x.columns,
    "Coefficient": model.coef_
})

print(coefficients)
print("Intercept:", model.intercept_)
