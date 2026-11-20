import argparse
import json
import os
import pickle
import random

DEFAULT_OUTPUT_JSON = "./code/RNN/train/split_func_file_caller.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split call-site entries from pickle files into train and test JSON sets."
    )
    parser.add_argument(
        "-i",
        "--input"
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
        help="Random seed for shuffling call-site entries (default: 42)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Set random seed for reproducibility
    random.seed(args.seed)

    train_funcs = []
    test_funcs = []

    print("Scanning pickle files and gathering caller-callee relationships...")
    for root, dirs, files in os.walk(args.input):
        for file in files:
            if file.endswith(".pkl"):
                pkl_path = os.path.join(root, file)
                try:
                    # Open with encoding='latin1' to handle Python 2 pickle compatibility
                    with open(pkl_path, "rb") as f:
                        binary_dict = pickle.load(f, encoding="latin1")

                    file_entries = []
                    # Check for function_calls dictionary
                    if "function_calls" in binary_dict and isinstance(binary_dict["function_calls"], dict):
                        for callee_name, callers in binary_dict["function_calls"].items():
                            if isinstance(callers, list):
                                for call_obj in callers:
                                    caller_name = call_obj.get("caller")
                                    indices = call_obj.get("call_instr_indices", [])
                                    if caller_name and isinstance(indices, list):
                                        for idx in indices:
                                            # Format: binary_file_name#callee_name#caller_name#call_insn_indice
                                            file_entries.append(f"{file}#{callee_name}#{caller_name}#{idx}")

                    # Shuffle and split call sites (80% train, 20% test)
                    random.shuffle(file_entries)
                    split_idx = int(len(file_entries) * 0.8)

                    for entry in file_entries[:split_idx]:
                        train_funcs.append(entry)
                    for entry in file_entries[split_idx:]:
                        test_funcs.append(entry)

                except Exception as e:
                    print(f"Skipping {file} due to error: {e}")

    split_dict = {
        "train": train_funcs,
        "test": test_funcs,
    }

    # Ensure output directory exists and write JSON
    output_dir = os.path.dirname(args.output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(args.output_json, "w") as f:
        json.dump(split_dict, f, indent=4)

    print(f"Successfully generated {args.output_json} for caller mode!")
    print(f"Total Train Call-site Entries: {len(train_funcs)}")
    print(f"Total Test Call-site Entries: {len(test_funcs)}")


if __name__ == "__main__":
    main()
