import pytest
import torch

from backend.app.config import load_currency_settings
from backend.app.services.currency_model import ModelUnavailable, load_model
from ml.scripts.smoke_currency_training_only import (
    ARCHITECTURE, CLASS_TO_INDEX, EXPERIMENT, INPUT_POLICY, MEAN, SIZE, STD,
    build_model, checkpoint_path, load_experimental, run,
)


def test_bounds_and_pretrained_requirements(tmp_path):
    target = checkpoint_path(tmp_path, "sample-run")
    assert target.name == "experimental-only.pth"
    with pytest.raises(ValueError, match="Run name"):
        checkpoint_path(tmp_path, "../production")
    target.parent.mkdir()
    with pytest.raises(ValueError, match="fresh run name"):
        checkpoint_path(tmp_path, "sample-run")
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="bounds"):
        run(missing, missing, missing, target, steps=9, batch_size=8)
    with pytest.raises(ValueError, match="pretrained"):
        run(missing, missing, missing, target, steps=1, batch_size=8)


def test_experimental_checkpoint_loads_strictly_and_production_rejects_it(tmp_path):
    path = tmp_path / "experimental-only.pth"
    model = build_model(None)
    payload = {
        "kind": EXPERIMENT, "architecture": ARCHITECTURE, "class_to_index": CLASS_TO_INDEX,
        "size": SIZE, "input_policy": INPUT_POLICY, "mean": list(MEAN), "std": list(STD),
        "experimental_state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    restored = load_experimental(path)
    assert restored.classifier[-1].out_features == len(CLASS_TO_INDEX) == 8
    assert torch.equal(restored.classifier[-1].weight, model.classifier[-1].weight)
    with pytest.raises(ModelUnavailable):
        load_model(path, "cpu")
    torch.save({**payload, "class_to_index": {"20": 0}}, path)
    with pytest.raises(ValueError, match="metadata"):
        load_experimental(path)


def test_currency_defaults_to_disabled(monkeypatch):
    monkeypatch.delenv("CURRENCY_ENABLED", raising=False)
    monkeypatch.setattr("backend.app.config.load_dotenv", lambda: None)
    load_currency_settings.cache_clear()
    try:
        assert not load_currency_settings().enabled
    finally:
        load_currency_settings.cache_clear()



def test_seeded_balancing_weights_minority_training_examples():
    from ml.scripts.train_currency import training_loader

    rows = [("majority", 0)] * 9 + [("minority", 1)]
    # The loader only needs sequence length for sampler construction.
    class Sample(list):
        pass

    examples = Sample(range(len(rows)))
    examples.rows = rows
    options = dict(seed=42, batch_size=2, workers=0, balance_classes=True)
    first = training_loader(examples, **options).sampler
    second = training_loader(examples, **options).sampler
    assert first.weights[0] == pytest.approx(1 / 3)
    assert first.weights[-1] == 1
    assert list(first) == list(second)
