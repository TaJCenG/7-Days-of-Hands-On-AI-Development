import pandas as pd

data = pd.read_csv("Day2EDA/StudentPerformanceFactors.csv")

print(data.head()) #print 5 rows of data
print(data.isnull().sum()) #print the number of missing values in each column
data.fillna({'Hours_Studied':data['Hours_Studied'].mean()},inplace=True)
clean = data.dropna() #delete the data which has no values
print(clean.isnull().sum())

