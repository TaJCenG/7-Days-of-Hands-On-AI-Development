# Create a list of 10 numbers
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Iterate and print square of each number
for num in numbers:
    square = num ** 2
    print(f"Square of {num} is {square}")

print("-----------------------------------------------------")
input_file = "Python/number.txt"
output_file = "Python/output.txt"

with open(input_file, "r") as infile:
    lines = infile.readlines()

with open(output_file, "w") as outfile:
    for line in lines:
        number = line.strip()
        if number:  # avoid empty lines
            squared = int(number) ** 2
            outfile.write(str(squared) + "\n")

print("Squares written to output.txt successfully!")
print("-----------------------------------------------------")
# Create a dictionary of students and their ages
students = {
    "Rahul": 20,
    "Anita": 22,
    "Kiran": 19,
    "Sneha": 21,
    "Vikram": 23
}

# Iterate through dictionary
for name, age in students.items():
    print(f"{name} is {age} years old.")
