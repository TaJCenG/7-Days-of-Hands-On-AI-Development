# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.datasets import fetch_california_housing

# Load the California housing dataset
data = fetch_california_housing(as_frame=True)
df = data.frame

# Step 1: Split the dataset into features (X) and target (y)
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Step 2: Split the data into training and testing sets (without interaction terms)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train a Linear Regression model (without interaction terms)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred_no_interaction = model.predict(X_test)

# Evaluate the model's performance without interaction terms
mse_no_interaction = mean_squared_error(y_test, y_pred_no_interaction)
r2_no_interaction = r2_score(y_test, y_pred_no_interaction)

# Step 4: Add interaction terms between variables using PolynomialFeatures
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_poly = poly.fit_transform(X)

# Step 5: Split the data again into training and testing sets (with interaction terms)
X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(X_poly, y, test_size=0.2, random_state=42)

# Step 6: Train a Linear Regression model (with interaction terms)
model_poly = LinearRegression()
model_poly.fit(X_train_poly, y_train_poly)
y_pred_with_interaction = model_poly.predict(X_test_poly)

# Evaluate the model's performance with interaction terms
mse_with_interaction = mean_squared_error(y_test_poly, y_pred_with_interaction)
r2_with_interaction = r2_score(y_test_poly, y_pred_with_interaction)

# Step 7: Output the performance metrics for comparison
performance_comparison = {
    "Without Interaction Terms": {
        "Mean Squared Error": mse_no_interaction,
        "R-squared": r2_no_interaction
    },
    "With Interaction Terms": {
        "Mean Squared Error": mse_with_interaction,
        "R-squared": r2_with_interaction
    }
}

# Print the comparison
print(performance_comparison)

#Experiment with a Ridge or Lasso regression model on the dataset, 
# and compare the results with the regular Linear Regression model.
# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import fetch_california_housing

# Load the California housing dataset
data = fetch_california_housing(as_frame=True)
df = data.frame

# Step 1: Split the dataset into features (X) and target (y)
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Step 2: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train a Linear Regression model
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
y_pred_linear = linear_model.predict(X_test)

# Step 4: Train a Ridge Regression model (with regularization)
ridge_model = Ridge(alpha=1.0)  # Adjust alpha for more/less regularization
ridge_model.fit(X_train, y_train)
y_pred_ridge = ridge_model.predict(X_test)

# Step 5: Train a Lasso Regression model (with regularization)
lasso_model = Lasso(alpha=0.1)  # Adjust alpha for more/less regularization
lasso_model.fit(X_train, y_train)
y_pred_lasso = lasso_model.predict(X_test)

# Step 6: Evaluate the models' performance
performance_comparison = {
    "Linear Regression": {
        "Mean Squared Error": mean_squared_error(y_test, y_pred_linear),
        "R-squared": r2_score(y_test, y_pred_linear)
    },
    "Ridge Regression": {
        "Mean Squared Error": mean_squared_error(y_test, y_pred_ridge),
        "R-squared": r2_score(y_test, y_pred_ridge)
    },
    "Lasso Regression": {
        "Mean Squared Error": mean_squared_error(y_test, y_pred_lasso),
        "R-squared": r2_score(y_test, y_pred_lasso)
    }
}

# Print the comparison of the models' performance
print("Model Performance Comparison:")
for model, metrics in performance_comparison.items():
    print(f"\n{model}:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

#Find a dataset of your choice, split it, train a regression model, and evaluate the results.
# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import fetch_california_housing

# Step 1: Load a dataset (Boston Housing Dataset in this case)
boston = fetch_california_housing()
df = pd.DataFrame(boston.data, columns=boston.feature_names)
df['PRICE'] = boston.target  # Adding the target variable (house prices)

# Step 2: Split the dataset into features (X) and target (y)
X = df.drop('PRICE', axis=1)  # Features
y = df['PRICE']  # Target variable (house prices)

# Step 3: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Make predictions on the test data
y_pred = model.predict(X_test)

# Step 6: Evaluate the model's performance
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Output the evaluation metrics
print(f"Mean Squared Error: {mse:.4f}")
print(f"R-squared: {r2:.4f}")

# Display the first few predicted vs actual values
comparison_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print("\nComparison of Actual vs Predicted Prices:")
print(comparison_df.head())