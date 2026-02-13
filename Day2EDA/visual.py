import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("students_dict.csv")

# plt.scatter(data['Age'], data['Marks'])
#plt.plot(data['Age'], data['Marks'])
plt.bar(data['Age'], data['Marks'])
plt.xlabel('Age')
plt.ylabel('Marks')
plt.title('Age vs Marks')
plt.show()

"""
pairplot() works best with numeric data.

If Gender is text ("Male/Female"), it may not work properly unless encoded.
"""
sns.pairplot(data[['Age', 'Gender']])
plt.show()



"""
✅ What is Heatmap?

A heatmap shows numbers using colors.
Red → Strong positive
Blue → Strong negative
Light color → Weak correlation

data.corr() → Finds correlation
annot=True → Shows numbers inside boxes
cmap="coolwarm" → Color style
"""
sns.heatmap(data[['Age', 'Marks']].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()
"""
Simple Understanding

Heatmap → "How strongly are columns related?"

Pairplot → "How does each variable relate visually?"
"""