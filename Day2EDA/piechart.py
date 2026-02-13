import pandas as pd
import matplotlib.pyplot as plt

# Load Titanic dataset
data = pd.read_csv("titanic.csv")

# Count survival values
survival_counts = data['Survived'].value_counts()

# Pie chart
plt.pie(survival_counts,
        labels=['Did Not Survive', 'Survived'],
        autopct='%1.1f%%')

plt.title("Titanic Survival Proportion")
plt.show()

# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Load the Titanic dataset from seaborn
titanic = sns.load_dataset('titanic')

# Step 2: Count the number of survivors and non-survivors
survival_counts = titanic['survived'].value_counts()

# Step 3: Create labels for the pie chart
labels = ['Did not survive', 'Survived']

# Step 4: Create the pie chart
plt.figure(figsize=(6, 6))
plt.pie(survival_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
plt.title('Proportion of Passengers Who Survived vs. Did Not Survive')
plt.show()