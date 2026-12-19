import pytest
import torch
from torch.utils.data import DataLoader

from src.config import Config, load_config
from src.data.multiblock import MaskCollator, apply_masks

CFG = load_config()
MASK = CFG.mask.model_dump()


def test_training_reaches_every_patch() -> None:
    """All 196 patches can appear in both target and visible context masks."""
    assert CFG.mask.include_last_position
    collator = MaskCollator(CFG.data.crop_size, **MASK, seed=42)
    batch = [torch.zeros(3, 224, 224)]
    visible, targets = set(), set()
    for _ in range(256):
        _, enc, pred = collator(batch)
        visible.update(enc[0].flatten().tolist())
        targets.update(torch.cat(pred).flatten().tolist())
    assert targets == visible == set(range(196))


def test_original_masks() -> None:
    """Older snapshots retain exclusive placement and row-major truncation."""
    snapshot = CFG.model_dump()
    del snapshot["mask"]["include_last_position"]
    original = Config.model_validate(snapshot)
    batch = [torch.zeros(3, 224, 224), torch.ones(3, 224, 224)]
    images, enc, pred = MaskCollator(CFG.data.crop_size, **original.mask.model_dump(), seed=42)(batch)
    assert torch.equal(images, torch.stack(batch))
    assert len(enc) == 1 and len(pred) == 4
    for mask in enc + pred:
        assert mask.dtype == torch.long and mask.shape[0] == 2
        assert mask.min() >= 0 and mask.max() < 196
        assert (mask % 14 < 13).all() and (mask // 14 < 13).all()

    initial = torch.arange(196).reshape(14, 14)[:13, :13].flatten()
    expected = []
    for i in range(2):
        targets = torch.cat([mask[i] for mask in pred])
        expected.append(initial[~torch.isin(initial, targets)])
    k = min(map(len, expected))
    assert k > 10
    assert torch.equal(enc[0], torch.stack([row[:k] for row in expected]))

    tokens = torch.arange(392).reshape(2, 196, 1)
    gathered = apply_masks(tokens, pred)
    for i, mask in enumerate(pred):
        assert torch.equal(gathered[2*i, :, 0], mask[0])
        assert torch.equal(gathered[2*i+1, :, 0], mask[1] + 196)


@pytest.mark.parametrize("workers", [0, 2])
def test_reproducibility(workers: int) -> None:
    """Workers must generate distinct masks and reproduce them on a new run."""
    batch = [torch.zeros(3, 224, 224)] * 4
    runs = []
    for _ in range(2):
        collator = MaskCollator(CFG.data.crop_size, **MASK, seed=5)
        loader = DataLoader(batch, batch_size=2, num_workers=workers, collate_fn=collator)
        runs.append([torch.stack(pred) for _, _, pred in loader])
    assert not torch.equal(runs[0][0], runs[0][1])
    for first, second in zip(*runs):
        assert torch.equal(first, second)


def test_impossible_context() -> None:
    """A strict minimum of 169 cannot fit in a 13 by 13 context."""
    with pytest.raises(ValueError, match="more than 169"):
        MaskCollator(CFG.data.crop_size, **{**MASK, "enc_min_keep": 169})([torch.zeros(3, 224, 224)])
