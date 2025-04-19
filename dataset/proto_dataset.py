import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
from torchvision.io import read_video
import random

MAX_FRAMES = 224


class SignLanguageDataset(Dataset):
    def __init__(self, dataset_dir):
        """
        Initialize the dataset.

        Args:
            dataset_dir (str): Path to the dataset directory with subdirectories for each class.
        """
        self.dataset_dir = dataset_dir

        # Get list of class names from subdirectories
        self.class_names = sorted(os.listdir(dataset_dir))

        # Map class names to integer labels (0 to C-1, where C is number of classes)
        self.class_to_label = {
            class_name: i for i, class_name in enumerate(self.class_names)
        }

        # List to store (sample_path, label) tuples
        self.samples = []

        # Dictionary to map each label to list of indices in self.samples
        self.label_to_indices = {i: [] for i in range(len(self.class_names))}

        # Populate samples and label_to_indices
        for class_name in self.class_names:
            class_dir = os.path.join(dataset_dir, class_name)
            label = self.class_to_label[class_name]
            for file_name in os.listdir(class_dir):
                if file_name.endswith(".mp4"):  # selecting specific file extension
                    file_path = os.path.join(class_dir, file_name)
                    self.samples.append((file_path, label))
                    self.label_to_indices[label].append(len(self.samples) - 1)

    def __len__(self):
        """Return the total number of samples."""
        return len(self.samples)

    def __getitem__(self, index):
        """
        Load and return an sample and its label.

        Args:
            index (int): Index of the sample to fetch.

        Returns:
            tuple: (sample, label) where sample is a tensor and label is an integer.
        """
        file_path, label = self.samples[index]
        sample = np.load(file_path)  # Load numpy array
        sample = (
            torch.from_numpy(sample).float().permute(3, 0, 1, 2)
        )  # Convert to torch and permute dimensions
        return sample, label


class LSA64Dataset(Dataset):
    def __init__(self, dataset_dir, load_to_memory=True):
        """
        Initialize the dataset.

        Args:
            dataset_dir (str): Path to the dataset directory with all video samples.
        """
        self.dataset_dir = dataset_dir
        # List to store (sample_path, label) tuples
        self.samples = []
        self.label_to_indices = {}
        self.load_to_memory = load_to_memory

        for file_name in os.listdir(self.dataset_dir):
            if file_name.endswith(".mp4"):  # selecting specific file extension
                label = int(
                    file_name[:3]
                )  # 3 first digits represent class integer (starting with 0)
                sample = os.path.join(self.dataset_dir, file_name)
                if self.load_to_memory:
                    sample = self.__load_video(sample, expected_shape=(224, 224))
                self.samples.append((sample, label))
                sample_index = len(self.samples) - 1
                if label not in self.label_to_indices:
                    self.label_to_indices[label] = []
                self.label_to_indices[label].append(sample_index)
        if self.load_to_memory:
            print(f"Dataset loaded, n samples :: {len(self.samples)}")

    def __len__(self):
        """Return the total number of samples."""
        return len(self.samples)

    def __load_video(self, video_path, expected_shape=(224, 224)):
        sample, _, _ = read_video(video_path, pts_unit="sec", output_format="TCHW")
        sample = sample.to(torch.float32)
        sample = sample.permute(1, 0, 2, 3)
        sample = F.interpolate(
            sample, size=expected_shape, mode="bilinear", align_corners=False
        )
        sample = sample / 255.0
        return sample

    def __getitem__(self, index):
        """
        Load and return an sample and its label.

        Args:
            index (int): Index of the sample to fetch.

        Returns:
            tuple: (sample, label) where sample is a tensor and label is an integer.
        """
        sample, label = self.samples[index]
        if not self.load_to_memory:
            sample = self.__load_video(sample, expected_shape=(224, 224))
        return sample, label


class LSA64DatasetLoaded(Dataset):
    def __init__(self, dataset_dir):
        """
        Initialize the dataset.

        Args:
            dataset_dir (str): Path to the dataset directory with all video samples.
        """
        self.dataset_dir = dataset_dir
        self.tensor_samples = None
        # List to store (sample_path, label, start frame, end frame) tuples
        self.samples = []
        self.label_to_indices = {}

        for file_name in os.listdir(self.dataset_dir):
            if file_name.endswith(".mp4"):  # selecting specific file extension
                label = int(
                    file_name[:3]
                )  # 3 first digits represent class integer (starting with 0)
                file_path = os.path.join(self.dataset_dir, file_name)
                sample = self.__load_video(file_path)
                start = self.samples[-1][3] if self.samples else 0
                stop = start + sample.size(1)
                self.samples.append((file_path, label, start, stop))
                self.tensor_samples = (
                    torch.cat([self.tensor_samples, sample], dim=1)
                    if self.tensor_samples is not None
                    else sample
                )
                sample_index = len(self.samples) - 1
                if label not in self.label_to_indices:
                    self.label_to_indices[label] = []
                self.label_to_indices[label].append(sample_index)
        print(f"Loaded :: {len(self.samples)} samples")

    def __len__(self):
        """Return the total number of samples."""
        return len(self.samples)

    def __load_video(self, video_path, expected_shape=(224, 224)):
        sample, _, _ = read_video(video_path, pts_unit="sec", output_format="TCHW")
        sample = sample.to(torch.float32)
        sample = sample.permute(1, 0, 2, 3)
        sample = F.interpolate(
            sample, size=expected_shape, mode="bilinear", align_corners=False
        )
        sample = sample / 255.0
        return sample

    def __getitem__(self, index):
        """
        Load and return an sample and its label.

        Args:
            index (int): Index of the sample to fetch.

        Returns:
            tuple: (sample, label) where sample is a tensor and label is an integer.
        """
        _, label, start, stop = self.samples[index]
        return self.tensor_samples[:, start:stop, :, :], label


class EpisodeSampler(Sampler):
    def __init__(self, dataset, N, K, Q, episodes_per_epoch):
        """
        Initialize the episode sampler.

        Args:
            dataset (SignLanguageDataset): The dataset instance.
            N (int): Number of classes per episode (N-way).
            K (int): Number of support samples per class.
            Q (int): Number of query samples per class.
            episodes_per_epoch (int): Number of episodes per training epoch.
        """
        self.dataset = dataset
        self.N = N
        self.K = K
        self.Q = Q
        self.episodes_per_epoch = episodes_per_epoch
        self.label_to_indices = dataset.label_to_indices
        self.labels = list(self.label_to_indices.keys())

    def __iter__(self):
        """Generate indices for each episode."""
        for _ in range(self.episodes_per_epoch):
            # Randomly select N classes
            selected_classes = random.sample(self.labels, self.N)
            selected_classes.sort()  # Sort for consistent ordering

            support_indices = []
            query_indices = []

            # For each class, select K support and Q query samples
            for class_label in selected_classes:
                class_indices = self.label_to_indices[class_label]
                selected = random.sample(
                    class_indices, self.K + self.Q
                )  # Ensure K + Q samples available
                support_indices.extend(selected[: self.K])
                query_indices.extend(selected[self.K :])

            # Yield indices: support followed by query
            yield support_indices + query_indices

    def __len__(self):
        """Return the number of episodes per epoch."""
        return self.episodes_per_epoch


def video_pad(samples, length, mode="zeros"):
    if mode == "zeros":
        if samples.shape[1] < length:
            padding = torch.zeros(
                samples.shape[0], length - samples.shape[1], *samples.shape[2:]
            )
            samples = torch.cat((samples, padding), dim=1)
    elif mode == "last":
        last_frame = samples[:, -1, :, :]
        if samples.shape[1] < length:
            padding = last_frame.unsqueeze(1).repeat(1, length - samples.shape[1], 1, 1)
            samples = torch.cat((samples, padding), dim=1)
    return samples


class EpisodeCollate:
    def __init__(self, N, K, Q, padding_fun=lambda a: a):
        """
        Initialize the collate function.

        Args:
            N (int): Number of classes per episode.
            K (int): Number of support samples per class.
            Q (int): Number of query samples per class.
        """
        self.N = N
        self.K = K
        self.Q = Q
        self.padding_fun = padding_fun

    def __call__(self, batch):
        """
        Process the batch into support and query sets.

        Args:
            batch (list): List of (sample, label) tuples from the Dataset.

        Returns:
            tuple: (support_samples, support_labels, query_samples, query_labels)
        """
        # find max length of frame
        max_len = max(emb.size(2) for emb, _ in batch)
        max_len = min(max_len, MAX_FRAMES)
        max_len = (max_len // 8) * 8
        # Split into support and query
        support_samples = torch.stack(
            [
                self.padding_fun(emb, length=max_len)
                for emb, _ in batch[: self.N * self.K]
            ]
        )
        query_samples = torch.stack(
            [
                self.padding_fun(emb, length=max_len)
                for emb, _ in batch[self.N * self.K :]
            ]
        )

        support_labels = torch.tensor([i // self.K for i in range(self.N * self.K)])
        query_labels = torch.tensor([i // self.Q for i in range(self.N * self.Q)])

        return support_samples, support_labels, query_samples, query_labels
