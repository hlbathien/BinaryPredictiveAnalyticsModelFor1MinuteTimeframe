import pandas as pd

# Define the path to the CSV file
file_path = '../data/processed/data_with_features.csv'

# Read the CSV file
df = pd.read_csv(file_path)

# Display the first 5 rows of the dataframe
print(df.head())