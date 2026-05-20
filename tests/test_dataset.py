import numpy as np

from sleep_n1.dataset import ContextSleepDataset, SubjectRecord


def test_context_dataset_edge_padding():
    record = SubjectRecord(subject_id="S1", x=np.random.randn(3, 3000).astype("float32"), y=np.array([0, 1, 2]), sample_rate=100)
    dataset = ContextSleepDataset([record], context=5)
    item = dataset[0]
    assert item["x"].shape == (5, 1, 3000)
    assert item["y"].item() == 0
    assert item["transition"].item() == 1
