"""
Continual-learning additions for the episodic datasets. Sits next to proto_dataset.py and only
*uses* it (no edits to that file are required).

  make_replay_buffer_list    -> bounded, class-balanced, signer-stratified list of files from the old task
  ReplayEpisodeSampler       -> MixedEpisodeSampler + (a) per-episode source choice, (b) K+Q sanity checks
  make_episode_loader_factory-> callable that builds a DataLoader of episodes from ANY dataset
                                (used by EWC / MAS to estimate importance on the old task)
"""
import random
from collections import defaultdict

from torch.utils.data import DataLoader

from .proto_dataset import MixedEpisodeSampler, EpisodeSampler


def make_replay_buffer_list(sample_list, per_class, min_samples=None, seed=123):
    """
    Select at most `per_class` clips per class from the OLD task's train list (same file-name convention
    as SignLanguageDatasetExtended: '<signer>_<label>_...'). Selection is round-robin over signers, so the
    buffer is signer-diverse (same philosophy as the stratified sampling in your Track B).
      per_class=None  -> unbounded: returns the whole list (this is what your current replay does)
      min_samples     -> classes that end up with fewer clips are dropped (they cannot form a K+Q episode);
                         pass K_SUPPORT + Q_QUERY.
    The result is a list of file names -> SignLanguageDatasetExtended(OLD_PATH, buffer_list).
    """
    if per_class is None:
        return list(sample_list)
    by_class = defaultdict(lambda: defaultdict(list))
    for f in sample_list:
        signer, label, *_ = f.split("_")
        by_class[int(label)][signer].append(f)

    rng = random.Random(seed)
    buffer, dropped = [], []
    for label in sorted(by_class):
        signers = sorted(by_class[label])
        rng.shuffle(signers)
        for s in signers:
            by_class[label][s].sort()
            rng.shuffle(by_class[label][s])
        picked = []
        while len(picked) < per_class and any(by_class[label][s] for s in signers):
            for s in signers:
                if by_class[label][s] and len(picked) < per_class:
                    picked.append(by_class[label][s].pop())
        if min_samples is not None and len(picked) < min_samples:
            dropped.append(label)
            continue
        buffer.extend(picked)
    print(f"Replay buffer: {len(buffer)} clips, {len(by_class) - len(dropped)} classes "
          f"({per_class}/class); dropped classes (too few clips): {dropped}")
    return buffer


class ReplayEpisodeSampler(MixedEpisodeSampler):
    """
    Same contract as MixedEpisodeSampler (source A = current task, source B = replay buffer), plus:

    source_mode="per_class"   -> exactly your current behaviour: each of the N classes comes from B with
                                 prob. replay_prob, so one episode can mix languages.
    source_mode="per_episode" -> the whole episode is drawn from B with prob. replay_prob, otherwise from A.
                                 Avoids the 'which dataset is this?' shortcut inside an episode. Note that
                                 replay_prob now means "fraction of replay EPISODES" (not classes).
    Also filters out classes with fewer than K+Q clips and fails early if a pool cannot supply N classes
    (the parent class would loop forever / raise deep inside random.sample).
    """

    def __init__(self, mixed_dataset, N, K, Q, episodes_per_epoch, replay_prob=0.0,
                 source_mode="per_episode", source_a="A", source_b="B"):
        super().__init__(mixed_dataset, N, K, Q, episodes_per_epoch,
                         replay_prob=replay_prob, source_a=source_a, source_b=source_b)
        assert source_mode in ("per_class", "per_episode")
        self.source_mode = source_mode
        need = K + Q
        self.labels_a = [c for c in self.labels_a if len(self.label_to_indices[c]) >= need]
        self.labels_b = [c for c in self.labels_b if len(self.label_to_indices[c]) >= need]
        if len(self.labels_a) < N:
            raise ValueError(f"source A has only {len(self.labels_a)} classes with >= {need} clips (need N={N})")
        if replay_prob > 0 and len(self.labels_b) < N and source_mode == "per_episode":
            raise ValueError(f"replay buffer has only {len(self.labels_b)} classes with >= {need} clips (need N={N})")

    def _sample_classes(self):
        if self.source_mode == "per_class":
            return super()._sample_classes()
        use_b = self.labels_b and random.random() < self.replay_prob
        pool = self.labels_b if use_b else self.labels_a
        return random.sample(pool, self.N)


def make_episode_loader_factory(dataset, collate_fn, N, K, Q, n_episodes, num_workers=4):
    """Returns a zero-argument callable that builds a fresh episodic DataLoader (existing EpisodeSampler +
    your existing EpisodeCollate) over `dataset` — e.g. the FULL old task for EWC / MAS importance."""
    def factory():
        return DataLoader(
            dataset,
            batch_sampler=EpisodeSampler(dataset, N, K, Q, n_episodes),
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True,
        )
    return factory
