import os
import random
import argparse
import shutil

random.seed(123)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSA64 dataset splitter")
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to the dataset directory that contains .mp4 files",
    )
    parser.add_argument(
        "--train_split_path",
        type=str,
        default="train",
        help="Default directory for training samples",
    )
    parser.add_argument(
        "--test_split_path",
        type=str,
        default="test",
        help="Default directory for test samples",
    )

    parser.add_argument("--split_size", type=float, default=0.2, help="Split test size")
    args = parser.parse_args()

    labels = list(
        set([int(filename[:3]) for filename in os.listdir(args.dataset_path)])
    )
    test_labels = random.sample(labels, k=int(len(labels) * args.split_size))
    train_labels = [label for label in labels if label not in test_labels]

    print(f"Selected train labels :: {train_labels}")
    print(f"Selected test labels :: {test_labels}")

    os.makedirs(args.train_split_path, exist_ok=True)
    os.makedirs(args.test_split_path, exist_ok=True)

    print(f"Saving train files to directory :: {args.train_split_path}")
    print(f"Saving test files to directory :: {args.test_split_path}")

    for filename in os.listdir(args.dataset_path):
        filepath = os.path.join(args.dataset_path, filename)
        new_destination_train_path = os.path.join(args.train_split_path, filename)
        new_destination_test_path = os.path.join(args.test_split_path, filename)

        file_label = int(filename[:3])
        if file_label in train_labels and filename.endswith(".mp4"):
            shutil.copy(filepath, new_destination_train_path)
        elif file_label in test_labels and filename.endswith(".mp4"):
            shutil.copy(filepath, new_destination_test_path)
