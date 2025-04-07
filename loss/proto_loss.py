import torch
import torch.nn.functional as F


def prototypical_loss(
    support_embeddings, support_labels, query_embeddings, query_labels
):
    """
    Compute the prototypical loss for a few-shot learning task.

    Args:
        support_embeddings (torch.Tensor): Embeddings of support videos, shape (n_support, embedding_dim)
        support_labels (torch.Tensor): Labels of support embeddings, shape (n_support,)
        query_embeddings (torch.Tensor): Embeddings of query videos, shape (n_query, embedding_dim)
        query_labels (torch.Tensor): True labels of query embeddings, shape (n_query,)

    Returns:
        torch.Tensor: The computed prototypical loss (scalar)
    """
    # Identify unique classes
    unique_classes = torch.unique(support_labels)
    N = unique_classes.size(0)  # Number of classes

    # Compute prototypes (mean embeddings per class)
    prototypes = []
    for cls in unique_classes:
        # Mask to select embeddings for the current class
        cls_mask = support_labels == cls
        cls_embeddings = support_embeddings[cls_mask]
        # Compute the prototype as the mean of class embeddings
        prototype = cls_embeddings.mean(dim=0)
        prototypes.append(prototype)
    prototypes = torch.stack(prototypes)  # Shape: (N, embedding_dim)

    # Compute Euclidean distances between query embeddings and prototypes
    # Expand query embeddings to shape (n_query, N, embedding_dim)
    query_expanded = query_embeddings.unsqueeze(1).expand(-1, N, -1)
    # Expand prototypes to shape (n_query, N, embedding_dim)
    prototypes_expanded = prototypes.unsqueeze(0).expand(
        query_embeddings.size(0), -1, -1
    )
    # Compute squared Euclidean distances
    distances = torch.sum(
        (query_expanded - prototypes_expanded) ** 2, dim=2
    )  # Shape: (n_query, N)

    # Compute log probabilities using log_softmax
    log_probs = F.log_softmax(-distances, dim=1)  # Shape: (n_query, N)

    # Compute the loss negative log-likelihood
    # Map query labels to indices in unique_classes
    true_class_indices = torch.tensor(
        [unique_classes.tolist().index(label.item()) for label in query_labels],
        device=query_labels.device,
    )
    # Select log probabilities of true classes
    log_probs_true = log_probs[torch.arange(query_labels.size(0)), true_class_indices]
    # Compute the average negative log-likelihood loss
    loss = -log_probs_true.mean()

    # Compute accuracy
    pred_indices = torch.argmin(distances, dim=1)
    pred_labels = unique_classes[pred_indices]

    correct = (pred_labels == query_labels).sum().item()
    total = query_labels.size(0)
    accuracy = correct / total

    return loss, accuracy


# Test loss
if __name__ == "__main__":
    support_embeddings = torch.randn(10, 128)
    support_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    query_embeddings = torch.randn(5, 128)
    query_labels = torch.tensor([0, 1, 2, 3, 4])

    loss, acc = prototypical_loss(
        support_embeddings, support_labels, query_embeddings, query_labels
    )
    print(f"Prototypical Loss: {loss.item()}", f"Prototypocal accuracy: {acc}")
