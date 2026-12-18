import pytest
import torch

from groundtruth.model import ARCHITECTURES, ProbabilityModel, TileClassifier
from groundtruth.train import augment, to_model_input


@pytest.mark.parametrize("arch", ARCHITECTURES)
@pytest.mark.parametrize("tile_size", [20, 80])
def test_forward_gives_one_logit_per_tile(arch, tile_size):
    model = TileClassifier(arch, input_size=64, pretrained=False).eval()
    with torch.no_grad():
        logits = model(torch.rand(3, 3, tile_size, tile_size))
    assert logits.shape == (3,)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_head_and_body_parameters_partition_the_backbone(arch):
    model = TileClassifier(arch, pretrained=False)
    head = {id(p) for p in model.head_parameters()}
    body = {id(p) for p in model.body_parameters()}
    assert head and body and not head & body
    assert head | body == {id(p) for p in model.backbone.parameters()}
    # The head is the single-logit output layer: one weight row and one bias.
    assert sorted(p.numel() for p in model.head_parameters())[0] == 1


def test_probability_model_outputs_probabilities():
    model = ProbabilityModel(TileClassifier(pretrained=False)).eval()
    with torch.no_grad():
        probs = model(torch.rand(4, 3, 20, 20))
    assert probs.shape == (4,)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_to_model_input_reorders_and_scales():
    images = torch.zeros(2, 4, 5, 3, dtype=torch.uint8)
    images[..., 0] = 255  # red channel
    x = to_model_input(images)
    assert x.shape == (2, 3, 4, 5)
    assert x[:, 0].eq(1.0).all() and x[:, 1:].eq(0.0).all()


def test_augment_keeps_shape_range_and_is_reproducible():
    x = torch.rand(16, 3, 20, 20)
    a = augment(x, torch.Generator().manual_seed(7))
    b = augment(x, torch.Generator().manual_seed(7))
    assert a.shape == x.shape
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert torch.equal(a, b)
    assert not torch.equal(a, x)


def test_augment_only_rearranges_pixels_apart_from_colour_jitter():
    # A tile of one flat colour looks the same under every flip and rotation.
    x = torch.full((8, 3, 20, 20), 0.5)
    out = augment(x, torch.Generator().manual_seed(0))
    per_tile_spread = out.amax(dim=(1, 2, 3)) - out.amin(dim=(1, 2, 3))
    assert per_tile_spread.max() < 1e-6
