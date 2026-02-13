from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso

from LinearRegressionModel import X_test, X_train, X_test, y_train, y_test

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_scaled, y_train)
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train_scaled, y_train)

#https://chatgpt.com/s/t_698c3057ffe08191addfa3a5abe13a36