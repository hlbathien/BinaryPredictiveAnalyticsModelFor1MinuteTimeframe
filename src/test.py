import pandas as pd

# Read the CSV file
data = pd.read_csv('../data/processed/data_M1.csv')

# Count occurrences of each Direction value
direction_counts = data['Direction'].value_counts().sort_index()

# Display the results
print("Direction value counts:")
for direction, count in direction_counts.items():
    print(f"Direction {direction}: {count}")

# Alternative display as a table
print("\nAs a table:")
print(direction_counts)