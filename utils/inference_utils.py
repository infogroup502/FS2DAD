"""Ordered, fully covered windows and averaging on the physical timestamp axis."""
import numpy as np
from torch.utils.data import Dataset


class TimestampWindows(Dataset):
    def __init__(self, data, win_size, step):
        self.data = np.asarray(data)
        self.win_size = int(win_size)
        if self.data.ndim != 2 or len(self.data) == 0:
            raise ValueError('Expected nonempty [time, variables] preprocessed data')
        last = max(0, len(self.data) - self.win_size)
        self.starts = list(range(0, last + 1, int(step)))
        if self.starts[-1] != last:
            self.starts.append(last)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        window = self.data[start:start + self.win_size]
        if len(window) < self.win_size:
            window = np.pad(window, ((0, self.win_size - len(window)), (0, 0)), mode='edge')
        return window.astype(np.float32), start


class TimestampAverage:
    def __init__(self, length):
        self.total = np.zeros(length, dtype=np.float64)
        self.count = np.zeros(length, dtype=np.int64)

    def add(self, starts, scores):
        for start, score in zip(starts, scores):
            start = int(start)
            end = min(start + len(score), len(self.total))
            self.total[start:end] += score[:end-start]
            self.count[start:end] += 1

    def finish(self):
        if np.any(self.count == 0):
            raise RuntimeError('Some physical timestamps have no window score')
        return self.total / self.count


def series_from_loader(loader):
    dataset = loader.dataset
    mode = getattr(dataset, 'mode', '')
    if hasattr(dataset, 'data'):
        data = dataset.data
        labels = getattr(dataset, 'labels', None)
    else:
        field = 'train' if mode == 'train' else 'val' if mode == 'val' else 'test'
        data = getattr(dataset, field)
        labels = None if mode == 'train' else getattr(dataset, 'test_labels', None)
    data = np.asarray(data)
    if labels is not None:
        labels = np.asarray(labels)
        if len(labels) != len(data):
            raise ValueError(f'Label/series length mismatch: {len(labels)} != {len(data)}')
        if labels.ndim > 1:
            labels = labels.reshape(len(labels), -1).max(axis=1)
        labels = (labels > 0).astype(int)
    return data, labels


def reconstruction_objective(criterion, outputs, short_targets, long_targets, r, mode='bidirectional'):
    """Average every reconstruction AND consistency term across configurations."""
    la, lp, ga, gp = outputs[:4]
    count = len(la)
    local_a = sum(criterion(a, t) for a, t in zip(la, long_targets)) / count
    local_p = sum(criterion(a, t) for a, t in zip(lp, long_targets)) / count
    global_a = sum(criterion(a, t) for a, t in zip(ga, short_targets)) / count
    global_p = sum(criterion(a, t) for a, t in zip(gp, short_targets)) / count
    local_consistency = sum(criterion(a, p) for a, p in zip(la, lp)) / count
    global_consistency = sum(criterion(a, p) for a, p in zip(ga, gp)) / count
    local_loss = local_a + local_p + local_consistency
    global_loss = global_a + global_p + global_consistency
    total = local_loss if mode == 'short_to_long' else global_loss if mode == 'long_to_short' else r * local_loss + (1-r) * global_loss
    terms = (local_a, local_p, global_a, global_p,
             (local_consistency + global_consistency) / 2, total)
    return total, terms
