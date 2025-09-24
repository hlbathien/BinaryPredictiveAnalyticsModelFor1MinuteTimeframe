import os
from deploy import predict_next_bar

# Example OHLC data
example_data = """2025-05-09 00:45:00,1.12281,1.12296,1.12272,1.12277,0,0
2025-05-09 01:00:00,1.12276,1.12284,1.12225,1.12264,0,0
2025-05-09 01:15:00,1.12266,1.12278,1.12194,1.12205,0,1
2025-05-09 01:30:00,1.12205,1.12315,1.1218,1.12304,0,1
2025-05-09 01:45:00,1.12304,1.12364,1.12258,1.12357,0,1
2025-05-09 02:00:00,1.12356,1.12415,1.1232,1.12403,0,0
2025-05-09 02:15:00,1.12404,1.1242,1.12322,1.12351,0,1
2025-05-09 02:30:00,1.12351,1.12463,1.12351,1.12444,0,0
2025-05-09 02:45:00,1.12447,1.12474,1.124,1.124,0,1
2025-05-09 03:00:00,1.12399,1.12476,1.12368,1.12466,0,0
2025-05-09 03:15:00,1.12465,1.12487,1.12406,1.1244,0,1
2025-05-09 03:30:00,1.12439,1.12581,1.12439,1.12573,0,0
2025-05-09 03:45:00,1.12572,1.12581,1.12504,1.12515,0,0
2025-05-09 04:00:00,1.12511,1.12566,1.12471,1.12471,0,0
2025-05-09 04:15:00,1.12473,1.12496,1.1242,1.1244,0,1
2025-05-09 04:30:00,1.12442,1.1259,1.12442,1.12526,0,1
2025-05-09 04:45:00,1.12525,1.12564,1.12515,1.12563,0,0
2025-05-09 05:00:00,1.12561,1.12596,1.12513,1.12534,0,0
2025-05-09 05:15:00,1.12532,1.12558,1.12501,1.12508,0,0
2025-05-09 05:30:00,1.12507,1.12561,1.12492,1.12504,0,0
2025-05-09 05:45:00,1.12503,1.12504,1.12448,1.12459,0,0
2025-05-09 06:00:00,1.12461,1.12466,1.12422,1.1245,0,0
2025-05-09 06:15:00,1.12446,1.125,1.12424,1.12426,0,1
2025-05-09 06:30:00,1.12426,1.12486,1.12421,1.12478,0,0
2025-05-09 06:45:00,1.12479,1.12511,1.1244,1.12454,0,1
2025-05-09 07:00:00,1.12452,1.12547,1.1244,1.1254,0,0
2025-05-09 07:15:00,1.1254,1.12605,1.12435,1.12535,0,0
2025-05-09 07:30:00,1.12535,1.12554,1.12464,1.125,0,1
2025-05-09 07:45:00,1.125,1.12542,1.12439,1.12542,0,1
2025-05-09 08:00:00,1.12542,1.12563,1.12503,1.12557,0,0
2025-05-09 08:15:00,1.12558,1.12566,1.12504,1.12534,0,0"""

def main():
    # Path to model file - adjust if necessary
    model_path = "../models/lstm_model.keras"
    
    # Check if model exists, otherwise use example message
    if not os.path.exists(model_path):
        print(f"Warning: Model file not found at {model_path}")
        print("This example will still run but will create a new model file if executed.")
        print("You should train a model first using the modeling_15min.py script.")
    
    print("Running prediction on example data...")
    result = predict_next_bar(example_data, model_path)
    
    print("\nPrediction Result:")
    print(f"Signal: {result['signal']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Prediction Time: {result['prediction_time_ms']:.2f} ms")
    
    # Check if the prediction matches the last known target value
    last_target = example_data.strip().split('\n')[-1].split(',')[-1]
    print(f"\nLast known target value: {last_target}")
    print(f"Next bar prediction: {result['prediction']}")
    
    if str(result['prediction']) == last_target:
        print("Prediction matches the last target value!")
    else:
        print("Prediction differs from the last target value.")
        print("This is expected if the model is predicting the unknown next bar.")

if __name__ == "__main__":
    main()
