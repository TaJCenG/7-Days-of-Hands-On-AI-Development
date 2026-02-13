"""
Why Do We Visualize the Decision Boundary?

A classifier:

Learns a rule to separate classes

That rule is called a decision boundary

For Logistic Regression (with 2 features), the boundary is:

A straight line

We visualize it to:

See how well classes are separated

Understand model behavior

Detect overfitting / underfitting

Present results visually (very important in interviews)
"""
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score,classification_report
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import numpy as np
import matplotlib.pyplot as plt
data = pd.read_csv('spam_data.csv')
X = data.drop(['WordFreq_Free','WordFreq_Win','Spam'], axis=1)
y = data['Spam']
X_train, X_test, y_train, y_test = train_test_split(
     X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

h = 0.02
x_min, x_max = X_test.iloc[:, 0].min() - 1, X_test.iloc[:, 0].max() + 1
y_min, y_max = X_test.iloc[:, 1].min() - 1, X_test.iloc[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, h),
    np.arange(y_min, y_max, h)
)
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
plt.contourf(xx, yy, Z, alpha=0.8)
plt.scatter(
    X_test.iloc[:, 0],
    X_test.iloc[:, 1],
    c=y_test,
    edgecolors='k',
    marker='o'
)

plt.show()