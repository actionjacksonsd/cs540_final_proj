import argparse
import json
import os
import pickle
import random

DEFAULT_OUTPUT_JSON = "./code/RNN/train/split_func_file_callee.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split functions from pickle files into train and test JSON sets."
    )
    parser.add_argument(
        "-i",
        "--input",
        help="Path to the directory containing .pkl files",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_json",
        default=DEFAULT_OUTPUT_JSON,
        help=f"Path to the output JSON file (default: {DEFAULT_OUTPUT_JSON})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling functions (default: 42)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    train_funcs = []
    test_funcs = []

    print("Scanning pickle files and gathering functions...")
    for root, dirs, files in os.walk(args.input):
        for file in files:
            if file.endswith(".pkl"):
                pkl_path = os.path.join(root, file)
                try:
                    # Added encoding='latin1' to handle Python 2 pickle compatibility
                    with open(pkl_path, "rb") as f:
                        binary_dict = pickle.load(f, encoding="latin1")

                    if "functions" in binary_dict and isinstance(binary_dict["functions"], dict):
                        func_names = list(binary_dict["functions"].keys())

                        random.shuffle(func_names)
                        split_idx = int(len(func_names) * 0.8)

                        for fname in func_names[:split_idx]:
                            train_funcs.append(f"{file}#{fname}")
                        for fname in func_names[split_idx:]:
                            test_funcs.append(f"{file}#{fname}")
                except Exception as e:
                    print(f"Skipping {file} due to error: {e}")

    split_dict = {
        "train": train_funcs,
        "test": test_funcs,
    }

    output_dir = os.path.dirname(args.output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(args.output_json, "w") as f:
        json.dump(split_dict, f, indent=4)

    print(f"Successfully generated {args.output_json}!")
    print(f"Total Train Functions: {len(train_funcs)}")
    print(f"Total Test Functions: {len(test_funcs)}")


if __name__ == "__main__":
    main()
