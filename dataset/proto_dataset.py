import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
from torchvision.io import read_video
import random

MAX_FRAMES = 150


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

class LSA64Datasetv2(Dataset):
    def __init__(self, dataset_dir):
        """
        Initialize the dataset.

        Args:
            dataset_dir (str): Path to the dataset directory with all video samples.
        """
        self.dataset_dir = dataset_dir
        # List to store (sample_path, label) tuples
        self.samples = []
        self.label_to_indices = {}

        for file_name in os.listdir(self.dataset_dir):
            if file_name.endswith(".pth"):  # selecting specific file extension
                label = int(
                    file_name[:3]
                )  # 3 first digits represent class integer (starting with 0)
                sample = os.path.join(self.dataset_dir, file_name)
                self.samples.append((sample, label))
                sample_index = len(self.samples) - 1
                if label not in self.label_to_indices:
                    self.label_to_indices[label] = []
                self.label_to_indices[label].append(sample_index)
        print(f"Dataset initialized with {len(self.samples)} samples from {dataset_dir}")

    def __len__(self):
        """Return the total number of samples."""
        return len(self.samples)

    def __getitem__(self, index):
        sample, label = self.samples[index]
        sample = torch.load(sample, weights_only=True, map_location="cpu")
        return sample, label


# class SignLanguageDatasetExtended(Dataset):
#     def __init__(self, dataset_dir, sample_list):
#         self.samples = []
#         self.label_to_indices = {}

#         for file in sample_list:
#             file_path = os.path.join(dataset_dir, file)
#             if os.path.isfile(file_path) and file_path.endswith(".mp4"):
#                 filename_split = file.split("_")
#                 signer, label, *_ = filename_split
#                 label = int(label)
#                 self.samples.append((file_path, label, file.replace(".mp4", "").strip()))
#                 sample_index = len(self.samples) - 1
#                 if label not in self.label_to_indices:
#                     self.label_to_indices[label] = []
#                 self.label_to_indices[label].append(sample_index)
#         print(f"Dataset initialized with {len(self.samples)} samples from {dataset_dir}")

#     def __len__(self):
#         return len(self.samples)

#     def __load_video(self, video_path, expected_shape=(224, 224), num_frames=MAX_FRAMES):
#         sample, _, _ = read_video(video_path, pts_unit="sec", output_format="TCHW")
#         T = sample.shape[0]
#         idx = torch.linspace(0, T - 1, min(num_frames, T)).long()
#         sample = sample[idx].to(torch.float32)
#         sample = sample.permute(1, 0, 2, 3)  # CTHW
#         sample = F.interpolate(
#             sample, size=expected_shape, mode="bilinear", align_corners=False
#         )
#         sample = sample / 255.0
#         return sample

#     def __getitem__(self, index):
#         sample_path, label, _ = self.samples[index]
#         sample = self.__load_video(sample_path, expected_shape=(224, 224))
#         return sample, label


class SignLanguageDatasetExtended(Dataset):
    def __init__(self, dataset_dir, sample_list, max_frames=MAX_FRAMES):
        self.samples = []
        self.label_to_indices = {}
        self.max_frames = max_frames

        for file in sample_list:
            file_path = os.path.join(dataset_dir, file)
            # Accept both .mp4 and .pth formats
            if os.path.isfile(file_path) and file.endswith((".mp4", ".pth")):
                filename_split = file.split("_")
                signer, label, *_ = filename_split
                label = int(label)
                
                # Strip either extension cleanly
                sample_id = os.path.splitext(file)[0]
                self.samples.append((file_path, label, sample_id))
                
                sample_index = len(self.samples) - 1
                if label not in self.label_to_indices:
                    self.label_to_indices[label] = []
                self.label_to_indices[label].append(sample_index)

        print(f"Dataset initialized with {len(self.samples)} samples from {dataset_dir}")

    def __len__(self):
        return len(self.samples)

    def _load_sample(self, file_path, expected_shape=(224, 224)):
        if file_path.endswith(".mp4"):
            # Load raw video: returns (T, C, H, W)
            sample, _, _ = read_video(file_path, pts_unit="sec", output_format="TCHW")
            
            # Subsample along temporal dimension (T)
            T = sample.shape[0]
            if T > 0:
                idx = torch.linspace(0, T - 1, min(self.max_frames, T)).long()
                sample = sample[idx]
            
            sample = sample.to(torch.float32).permute(1, 0, 2, 3)  # Shape -> (C, T, H, W)
            sample = F.interpolate(
                sample, size=expected_shape, mode="bilinear", align_corners=False
            )
            sample = sample / 255.0
            
        elif file_path.endswith(".pth"):
            # Fast-load preprocessed tensor: expects shape (C, T, H, W)
            sample = torch.load(file_path, weights_only=True)
            
            # Subsample along temporal dimension (dim 1 = T)
            T = sample.shape[1]
            if T > 0 and T > self.max_frames:
                idx = torch.linspace(0, T - 1, self.max_frames).long()
                sample = sample[:, idx, :, :]
            
            # Cast to float32 and normalize if pre-saved as uint8 (0-255)
            # if sample.dtype == torch.uint8:
            #     sample = sample.to(torch.float32) / 255.0
            # elif sample.dtype != torch.float32:
            #     sample = sample.to(torch.float32)

        return sample

    def __getitem__(self, index):
        sample_path, label, _ = self.samples[index]
        sample = self._load_sample(sample_path, expected_shape=(224, 224))
        return sample, label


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
        padding_sample = torch.zeros(samples.shape[0], *samples.shape[2:])
    elif mode == "last":
        padding_sample = samples[:, -1, :, :]
    else:
        raise Exception(f"Unsupported padding type :: {mode}")
    if samples.shape[1] < length:
        padding = padding_sample.unsqueeze(1).repeat(1, length - samples.shape[1], 1, 1)
        samples = torch.cat((samples, padding), dim=1)
    else:
        samples = samples[:, :length, :, :]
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
        # max_len = max(emb.size(2) for emb, _ in batch)
        max_len = max(emb.size(1) for emb, _ in batch)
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

### Extension - mixed training
class MixedSignLanguageDataset(Dataset):
    """
    Wraps two datasets (each already exposing .samples / .label_to_indices,
    e.g. SignLanguageDatasetExtended for AUTSL, LSA64Datasetv2 for LSA64)
    into one combined index space. Labels are namespaced by source so class
    ids from the two datasets never collide, even though nothing downstream
    actually needs global label identity.
    """
    def __init__(self, dataset_a, dataset_b, source_names=("A", "B")):
        self.dataset_a = dataset_a
        self.dataset_b = dataset_b
        self.name_a, self.name_b = source_names

        self.samples = (
            [("A", i) for i in range(len(dataset_a))]
            + [("B", i) for i in range(len(dataset_b))]
        )

        offset_b = len(dataset_a)
        self.label_to_indices = {}
        for label, idxs in dataset_a.label_to_indices.items():
            self.label_to_indices[(self.name_a, label)] = list(idxs)
        for label, idxs in dataset_b.label_to_indices.items():
            self.label_to_indices[(self.name_b, label)] = [offset_b + i for i in idxs]

        self.labels_by_source = {
            self.name_a: [k for k in self.label_to_indices if k[0] == self.name_a],
            self.name_b: [k for k in self.label_to_indices if k[0] == self.name_b],
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        source, local_idx = self.samples[index]
        return self.dataset_a[local_idx] if source == "A" else self.dataset_b[local_idx]


class MixedEpisodeSampler(Sampler):
    """
    Same contract/output shape as EpisodeSampler. Each of the N classes per
    episode is drawn from source B with probability `replay_prob`, else from
    source A.

    replay_prob = 0.0  -> C1 naive fine-tune (pure AUTSL, source B unused)
    replay_prob = small (e.g. 0.15-0.2) -> C2 replay fine-tune
    replay_prob = 0.5, fresh init -> C3 joint training
    """
    def __init__(self, mixed_dataset, N, K, Q, episodes_per_epoch,
                 replay_prob=0.0, source_a="A", source_b="B"):
        self.N, self.K, self.Q = N, K, Q
        self.episodes_per_epoch = episodes_per_epoch
        self.replay_prob = replay_prob
        self.label_to_indices = mixed_dataset.label_to_indices
        self.labels_a = mixed_dataset.labels_by_source[source_a]
        self.labels_b = mixed_dataset.labels_by_source[source_b]
        if replay_prob > 0 and not self.labels_b:
            raise ValueError("replay_prob > 0 but source B has no classes")

    def _sample_classes(self):
        chosen, seen = [], set()
        while len(chosen) < self.N:
            pool = self.labels_b if (self.labels_b and random.random() < self.replay_prob) else self.labels_a
            c = random.choice(pool)
            if c not in seen:
                seen.add(c)
                chosen.append(c)
        return chosen

    def __iter__(self):
        for _ in range(self.episodes_per_epoch):
            selected_classes = sorted(self._sample_classes())
            support_indices, query_indices = [], []
            for c in selected_classes:
                picks = random.sample(self.label_to_indices[c], self.K + self.Q)
                support_indices.extend(picks[: self.K])
                query_indices.extend(picks[self.K :])
            yield support_indices + query_indices

    def __len__(self):
        return self.episodes_per_epoch
