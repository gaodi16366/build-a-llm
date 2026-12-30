import pytest
import torch

from build_llm.learning.data import make_regression_data, make_regression_loader


def test_regression_data_has_expected_shape_and_values() -> None:
    features, targets = make_regression_data(n_samples=8, seed=7)
    assert features.shape == (8, 1)
    assert targets.shape == (8, 1)
    torch.testing.assert_close(targets, 2.0 * features + 0.5)


def test_regression_data_repeats_for_the_same_seed() -> None:
    first = make_regression_data(n_samples=8, seed=7)
    second = make_regression_data(n_samples=8, seed=7)
    torch.testing.assert_close(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])


def test_loader_emits_complete_mini_batches() -> None:
    features, targets = make_regression_data(n_samples=8, seed=7)
    loader = make_regression_loader(
        features, targets, batch_size=4, shuffle=False, seed=7
    )
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0][0].shape == (4, 1)
    assert batches[0][1].shape == (4, 1)


def test_shuffled_loader_repeats_for_the_same_seed() -> None:
    features, targets = make_regression_data(n_samples=8, seed=7)
    first = make_regression_loader(
        features, targets, batch_size=4, shuffle=True, seed=7
    )
    second = make_regression_loader(
        features, targets, batch_size=4, shuffle=True, seed=7
    )
    for (first_x, _), (second_x, _) in zip(first, second, strict=True):
        torch.testing.assert_close(first_x, second_x)


def test_invalid_batch_size_is_rejected() -> None:
    features, targets = make_regression_data(n_samples=8, seed=7)
    with pytest.raises(ValueError, match="batch_size"):
        make_regression_loader(
            features, targets, batch_size=0, shuffle=False, seed=7
        )
