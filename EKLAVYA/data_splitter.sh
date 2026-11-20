#!/bin/bash

SOURCE_DIR="../data/clean_pickles"
TARGET_BASE="./"

echo "=== Starting automated utility suite extraction ==="

# Find all unique suite names using the naming pattern logic
suites=$(find "$SOURCE_DIR" -name "*.pkl" -exec basename {} \; | awk -F'-' '{print $(NF-1)}' | sort | uniq)

for suite in $suites; do
  folder_name="${suite}_pickles"
  target_dir="$TARGET_BASE/$folder_name"

  echo "Processing suite: $suite -> Creating $folder_name/"
  mkdir -p "$target_dir"

  # Copy matching pickle files into their dedicated suite folder
  find "$SOURCE_DIR" -name "*${suite}*.pkl" -exec cp {} "$target_dir/" \;

  # Count how many files were copied
  file_count=$(ls -1 "$target_dir" | wc -l)
  echo "  -> Copied $file_count files into $folder_name/"
done

echo "=== All utility suites successfully extracted! ==="
