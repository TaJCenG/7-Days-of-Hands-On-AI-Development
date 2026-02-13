from sklearn.preprocessing import MinMaxScaler
import pandas as pd
data = pd.DataFrame({
    'Age': [22, 25, 30, 35, 40],
    'Income': [10000, 15000, 20000, 25000, 30000]
})

scaler = MinMaxScaler()
data[['Age', 'Income']] = scaler.fit_transform(data[['Age', 'Income']])
print(data)


data_encoded = pd.get_dummies(data, columns=['Gender', 'Purchased'])





"""
✅ What is Feature Scaling?

Feature scaling means bringing numbers into the same range.

Example:
Age	Income
20	20000
40	80000

Problem:

Age range → 20–40

Income range → 20,000–80,000

Income values are MUCH bigger.

⚠ Some ML algorithms (like KNN, SVM, Linear Regression) get biased toward large numbers.

✅ What MinMaxScaler Does

It converts values into range 0 to 1.

So after scaling:

Age	Income
0.0	0.0
1.0	1.0

Now both features are in same range.

"""

"""
✅ What is Encoding?

Machines cannot understand text.

Example:

Gender	Purchased
Male	Yes
Female	No

ML models need numbers, not words.

✅ What get_dummies() Does (One-Hot Encoding)

It converts categories into 0 and 1.

After encoding:

Gender_Male	Gender_Female	Purchased_Yes	Purchased_No
1	0	1	0
0	1	0	1

Now everything is numeric ✅

🔥 Why Both Are Important
Concept	Why Needed
Feature Scaling	Makes numeric values comparable
Encoding	Converts text → numbers
🎯 Simple Rule to Remember

If column has text (Male/Female/City) → Use Encoding

If column has large numeric range differences → Use Scaling
"""