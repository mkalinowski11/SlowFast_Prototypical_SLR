from torch.utils.data import Sampler
import random
import torch
import torch.nn as nn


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
        assert all(
            len(indices) >= K for indices in self.label_to_indices.values()
        ), "Some classes have fewer than K samples."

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


def select_triplets(embeddings, labels, margin=1.0, mining_strategy="random"):
    """
    Select triplets from a batch of embeddings and labels for triplet loss.

    Args:
        embeddings (torch.Tensor): Tensor of shape (B, D) containing video embeddings.
        labels (torch.Tensor): Tensor of shape (B,) containing video labels.
        margin (float): Margin parameter for triplet loss (default: 1.0).
        mining_strategy (str): Triplet selection strategy ('random' or 'hard').

    Returns:
        list: List of triplets [(anchor_idx, positive_idx, negative_idx), ...].
    """
    B = embeddings.size(0)
    triplets = []

    # Compute pairwise distances between all embeddings
    # Shape: (B, B), where D[i,j] is the distance between embeddings[i] and embeddings[j]
    D = torch.cdist(embeddings, embeddings, p=2)  # Euclidean distance

    # Create masks for positives and negatives
    labels_equal = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()  # (B, B)
    pos_mask = labels_equal - torch.eye(
        B, device=labels.device
    )  # Exclude self (diagonal = 0)
    neg_mask = 1.0 - labels_equal  # Different labels

    if mining_strategy == "random":
        # Randomly select one positive and one negative per anchor
        for i in range(B):
            # Positive indices: where pos_mask[i] == 1
            pos_indices = torch.where(pos_mask[i] == 1)[0]
            if len(pos_indices) == 0:
                continue  # Skip if no positives available

            # Randomly select one positive
            pos_idx = pos_indices[
                torch.randint(len(pos_indices), (1,), device=labels.device)
            ].item()

            # Negative indices: where neg_mask[i] == 1
            neg_indices = torch.where(neg_mask[i] == 1)[0]
            if len(neg_indices) == 0:
                continue  # Skip if no negatives available

            # Randomly select one negative
            neg_idx = neg_indices[
                torch.randint(len(neg_indices), (1,), device=labels.device)
            ].item()

            triplets.append((i, pos_idx, neg_idx))

    elif mining_strategy == "hard":
        # Select the hardest positive and hardest negative per anchor
        # Hardest positive: Largest distance among positives
        # Hardest negative: Smallest distance among negatives
        # Only include triplets where loss > 0
        for i in range(B):
            # Positive distances: Mask non-positives with a large value
            pos_distances = D[i] + (1 - pos_mask[i]) * 1e6
            if pos_mask[i].sum() == 0:
                continue  # No positives available

            hardest_pos_idx = torch.argmin(pos_distances).item()
            pos_dist = D[i, hardest_pos_idx]

            # Negative distances: Mask non-negatives with a large negative value
            neg_distances = D[i] + (1 - neg_mask[i]) * (-1e6)
            if neg_mask[i].sum() == 0:
                continue  # No negatives available

            hardest_neg_idx = torch.argmin(neg_distances).item()
            neg_dist = D[i, hardest_neg_idx]

            # Include triplet if loss would be positive
            if pos_dist - neg_dist + margin > 0:
                triplets.append((i, hardest_pos_idx, hardest_neg_idx))

    else:
        raise ValueError(f"Unknown mining strategy: {mining_strategy}")

    return triplets


class TripletLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def calc_euclidean(self, x1, x2):
        return (x1 - x2).pow(2).sum(1)

    def forward(self, embeddings, triplets):
        # Handle empty triplets
        if len(triplets) == 0:
            return torch.tensor(0.0, device=embeddings.device), torch.tensor(
                0.0, device=embeddings.device
            )

        # Unpack triplet indices
        anchor_idx, pos_idx, neg_idx = zip(*triplets)

        # Extract embeddings
        anchors = embeddings[list(anchor_idx)]
        positives = embeddings[list(pos_idx)]
        negatives = embeddings[list(neg_idx)]

        # Compute distances (squared Euclidean)
        distance_positive = self.calc_euclidean(anchors, positives)
        distance_negative = self.calc_euclidean(anchors, negatives)

        # Compute loss (fixing the syntax error)
        losses = torch.clamp(
            distance_positive - distance_negative + self.margin, min=0.0
        )
        loss = losses.mean()

        # Compute accuracy
        correct_triplets = (distance_positive < distance_negative).float()
        accuracy = correct_triplets.mean()

        return loss, accuracy
