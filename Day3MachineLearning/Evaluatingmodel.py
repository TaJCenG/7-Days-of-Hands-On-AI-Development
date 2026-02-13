from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("housing.csv")
data.dropna(inplace=True)
x = data[['total_rooms']]
y = data['total_bedrooms']

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)
r2 = r2_score(y_test, y_pred)   

print("R^2 Score:", r2)