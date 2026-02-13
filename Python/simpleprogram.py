import pandas as pd


# Step 1: Read numbers from file
input_file = "Python/number.txt"
output_file = "Python/output.txt"

try:
    with open(input_file, "r") as infile:
        lines = infile.readlines()

    # Step 2: Process data (square each number)
    squared_numbers = []
    for line in lines:
        number = line.strip()
        if number:  # avoid empty lines
            num = float(number)   # convert to number
            squared = num ** 2
            squared_numbers.append(str(squared))

    # Step 3: Write results to output file
    with open(output_file, "w") as outfile:
        outfile.write("\n".join(squared_numbers))

    print("Processing complete. Check output.txt")

except FileNotFoundError:
    print("Error: number.txt not found.")
except ValueError:
    print("Error: File contains non-numeric values.")
