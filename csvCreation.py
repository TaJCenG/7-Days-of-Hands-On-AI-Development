import csv

file_name = "titanic.csv"

columns = ["Name", "Age", "Gender", "Survived", "City"]

rows = [
    {"Name": "Rahul", "Age": 20, "Gender": "Male", "Survived": "Yes", "City": "Delhi"},
    {"Name": "Anita", "Age": 22, "Gender": "Female", "Survived": "Yes", "City": "Mumbai"},
    {"Name": "Rashmi", "Age": 36, "Gender": "Male", "Survived": "No", "City": "Pun"},
    {"Name": "Sudheer", "Age": 40, "Gender": "Female", "Survived": "Yes", "City": "Sec"},
    {"Name": "Ram", "Age": 26, "Gender": "Male", "Survived": "Yes", "City": "Karim"},
    {"Name": "Bull", "Age": 42, "Gender": "Female", "Survived": "No", "City": "Hyder"},
]

with open(file_name, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

print("CSV file created using dictionary!")
