import pandas as pd

read_data = pd.read_csv("Day2EDA/StudentPerformanceFactors.csv")

print(read_data.head()) #print 5 rows of data
print(read_data.shape) #print how many rows and columns in the data
print(read_data.columns) #print the columns
print(read_data.info) #print summary of the data