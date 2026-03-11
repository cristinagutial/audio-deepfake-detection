"""
create_example_prediction.py — Generates the examples/prediction.pkl file.
Run this once to create the example file used in the README.
"""
import pandas as pd
import os

os.makedirs("examples", exist_ok=True)

example_df = pd.DataFrame({
    "uttid": ["raw_31131", "raw_30910", "raw_49920", "raw_1785", "raw_11332"],
    "predictions": [0.85, 0.23, 0.67, 0.91, 0.12],
})

example_df.to_pickle("examples/prediction.pkl")
print("Created examples/prediction.pkl")
print(example_df)
