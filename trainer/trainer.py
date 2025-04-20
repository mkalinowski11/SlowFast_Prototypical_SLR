import torch
import numpy as np
from tqdm import tqdm
import random


class Trainer:
    def __init__(
        self,
        model,
        loss_fn,
        optimizer,
        device,
        train_loader,
        val_loader=None,
        callbacks=[],
        config={},
    ):
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.callbacks = callbacks
        self.config = config
        self.epoch = 0
        self.losses = []
        self.accuracies = []
        self.val_losses = []
        self.val_accuracies = []

    def process_batch(self, batch):
        support_samples, support_labels, query_samples, query_labels = batch
        support_samples = support_samples.to(self.device)
        support_labels = support_labels.to(self.device)
        query_samples = query_samples.to(self.device)
        query_labels = query_labels.to(self.device)
        x = torch.cat([support_samples, query_samples], dim=0)
        preds = self.model(x)
        support_preds = preds[: support_samples.shape[0]]
        query_preds = preds[support_samples.shape[0] :]
        return support_preds, support_labels, query_preds, query_labels

    def train_epoch(self, epoch_idx=None, verbose=False):
        self.model.train()
        epoch_losses = []
        epoch_accuracies = []
        train_loader = tqdm(self.train_loader) if verbose else self.train_loader
        for batch in train_loader:
            self.optimizer.zero_grad()
            support_preds, support_labels, query_preds, query_labels = (
                self.process_batch(batch)
            )
            loss, acc = self.loss_fn(
                support_preds, support_labels, query_preds, query_labels
            )
            loss.backward()
            self.optimizer.step()
            epoch_losses.append(loss.item())
            epoch_accuracies.append(acc)
            if verbose:
                train_loader.set_description(
                    f"Epoch [{epoch_idx}]: Loss: {loss:.4f}, Acc: {acc:.4f}"
                )
        return np.mean(epoch_losses), np.mean(epoch_accuracies)

    def load_checkpoint(self, checkpoint_path, validation=False):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if not validation:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "epoch" in checkpoint:
                self.epoch = checkpoint["epoch"]

    def validate(self, verbose=False):
        if self.val_loader is None:
            return None, None
        self.model.eval()
        val_losses = []
        val_accuracies = []
        with torch.no_grad():
            val_loader = tqdm(self.val_loader) if verbose else self.val_loader
            for batch in val_loader:
                support_preds, support_labels, query_preds, query_labels = (
                    self.process_batch(batch)
                )
                loss, acc = self.loss_fn(
                    support_preds, support_labels, query_preds, query_labels
                )
                val_losses.append(loss.item())
                val_accuracies.append(acc)
        return np.mean(val_losses), np.mean(val_accuracies)

    def train(self, n_epochs, verbose=False):
        for epoch_idx in range(self.epoch, self.epoch + n_epochs):
            self.epoch = epoch_idx
            self.on_epoch_start()
            mean_loss, mean_acc = self.train_epoch(epoch_idx, verbose)
            val_loss, val_acc = self.validate()
            self.losses.append(mean_loss)
            self.accuracies.append(mean_acc)
            if val_loss is not None:
                self.val_losses.append(val_loss)
                self.val_accuracies.append(val_acc)
            if verbose:
                print(
                    f"Epoch: {epoch_idx}, Loss: {mean_loss}, Accuracy: {mean_acc}, "
                    f"Val Loss: {val_loss or 'N/A'}, Val Acc: {val_acc or 'N/A'}"
                )
            self.on_epoch_end(
                loss=mean_loss, acc=mean_acc, val_loss=val_loss, val_acc=val_acc
            )

    def on_epoch_start(self):
        for callback in self.callbacks:
            if hasattr(callback, "on_epoch_start"):
                callback.on_epoch_start(self)

    def on_epoch_end(self, **kwargs):
        for callback in self.callbacks:
            if hasattr(callback, "on_epoch_end"):
                callback.on_epoch_end(self, **kwargs)


class TripletTrainer(Trainer):
    def __init__(
        self,
        model,
        loss_fn,
        optimizer,
        device,
        train_loader,
        val_loader=None,
        callbacks=[],
        config={},
    ):
        super().__init__(
            model,
            loss_fn,
            optimizer,
            device,
            train_loader,
            val_loader,
            callbacks,
            config,
        )

    def process_batch(self, batch):
        samples, labels = batch
        samples = samples.to(self.device)
        labels = labels.to(self.device)
        preds = self.model(samples)
        return preds, labels

    def __select_triplets(self, embeddings, labels):
        triplets = []
        for i, (emb, label) in enumerate(zip(embeddings, labels)):
            pos_indices = [j for j, l in enumerate(labels) if l == label and j != i]
            neg_indices = [j for j, l in enumerate(labels) if l != label]
            if pos_indices and neg_indices:
                pos_idx = random.choice(pos_indices)
                neg_idx = random.choice(neg_indices)
                triplets.append((i, pos_idx, neg_idx))
        return triplets

    def train_epoch(self, epoch_idx=None, verbose=False):
        self.model.train()
        epoch_losses = []
        epoch_accuracies = []
        train_loader = tqdm(self.train_loader) if verbose else self.train_loader
        for batch in train_loader:
            self.optimizer.zero_grad()
            embeddings, labels = self.process_batch(batch)
            triplets = self.__select_triplets(embeddings, labels)
            loss, acc = self.loss_fn(embeddings, triplets)
            loss.backward()
            self.optimizer.step()
            epoch_losses.append(loss.item())
            epoch_accuracies.append(acc)
            if verbose:
                train_loader.set_description(
                    f"Epoch [{epoch_idx}]: Loss: {loss:.4f}, Acc: {acc:.4f}"
                )
        return np.mean(epoch_losses), np.mean(epoch_accuracies)
