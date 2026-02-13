import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("housing.csv")
x = data[['total_rooms']]

X_train, X_test, y_train, y_test = train_test_split(x, data['total_bedrooms'], test_size=0.2, random_state=42)
print(X_train.shape)