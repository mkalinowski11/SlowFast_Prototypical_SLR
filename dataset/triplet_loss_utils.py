from torch.utils.data import Sampler
import random
import torch

class TripletSampler(Sampler):
    def __init__(self, dataset, P, K, batches_per_epoch):
        """
        Initialize the triplet sampler.

        Args:
            dataset (LSA64Dataset): The dataset instance.
            P (int): Number of classes per batch.
            K (int): Number of samples per class.
            batches_per_epoch (int): Number of batches per training epoch.
        """
        self.dataset = dataset
        self.P = P
        self.K = K
        self.batches_per_epoch = batches_per_epoch
        self.label_to_indices = dataset.label_to_indices
        self.labels = list(self.label_to_indices.keys())
        
        # Ensure each class has at least K samples
        assert all(len(indices) >= K for indices in self.label_to_indices.values()), \
            "Some classes have fewer than K samples."

    def __iter__(self):
        """Generate indices for each batch."""
        for _ in range(self.batches_per_epoch):
            # Randomly select P classes
            selected_classes = random.sample(self.labels, self.P)
            
            # For each class, select K samples
            batch_indices = []
            for class_label in selected_classes:
                class_indices = self.label_to_indices[class_label]
                selected = random.sample(class_indices, self.K)
                batch_indices.extend(selected)
            
            yield batch_indices

    def __len__(self):
        """Return the number of batches per epoch."""
        return self.batches_per_epoch


class TripletCollate:
    def __init__(self, padding_fun):
        """
        Initialize the collate function.

        Args:
            padding_fun (callable): Function to pad videos to a specified length.
                                   Takes (sample, length) as arguments.
        """
        self.padding_fun = padding_fun

    def __call__(self, batch):
        """
        Process the batch for triplet loss.

        Args:
            batch (list): List of (sample, label) tuples from the Dataset.

        Returns:
            tuple: (samples, labels) where samples is a tensor of shape (P*K, C, T_max, H, W)
                   and labels is a tensor of shape (P*K,).
        """
        # Find the maximum number of frames in the batch
        max_len = max(sample.size(1) for sample, _ in batch)  # T dimension

        # Pad and stack samples
        padded_samples = [self.padding_fun(sample, max_len) for sample, _ in batch]
        samples = torch.stack(padded_samples)

        # Collect original labels
        labels = torch.tensor([label for _, label in batch], dtype=torch.long)

        return samples, labels