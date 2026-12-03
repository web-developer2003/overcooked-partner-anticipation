import pytest
import torch

from pa.models.net import AnticipationNet, losses


def batch(B=2, L=3, T=4):
    torch.manual_seed(0)
    return {
        "frames": torch.randint(0, 255, (B, L + T - 1, 75, 195, 3), dtype=torch.uint8),
        "labels": torch.tensor([[[0, 1], [2, -1], [7, 3]]] * B),
        "held": torch.zeros(B, L, 2, dtype=torch.long),
        "pots": torch.zeros(B, L, 2, dtype=torch.long),
        "pos_valid": torch.ones(B, L, dtype=torch.bool),
        "rule_feats": torch.rand(B, 9, 5).round(),
        "rule_mats": torch.rand(B, 13, 3).round(),
    }


@pytest.mark.parametrize("variant", ["vision", "film", "cons", "rule"])
@pytest.mark.parametrize("trunk", ["layer3", "layer4"])
def test_shapes_and_losses(variant, trunk):
    m = AnticipationNet(variant, T=4, trunk=trunk, pretrained=False).eval()
    b = batch()
    logits, aux = m(b["frames"], b["rule_feats"])
    assert logits.shape == (2, 3, 2, 8)
    assert bool(aux) == (variant in ("cons", "rule"))
    m2 = AnticipationNet(variant, T=4, trunk=trunk, pretrained=False, aux=True).eval()
    l2, aux2 = m2(b["frames"], b["rule_feats"])
    out2 = losses(m2, l2, aux2, b)
    assert "aux_held" in out2 and ("cons" in out2) == (variant in ("cons", "rule"))
    out = losses(m, logits, aux, b)
    assert torch.isfinite(out["total"]) and ("cons" in out) == (variant in ("cons", "rule"))
    out["total"].backward()


def test_vision_ignores_rules_and_film_uses_them():
    b = batch()
    v = AnticipationNet("vision", T=4, pretrained=False).eval()
    with torch.no_grad():
        a, _ = v(b["frames"], b["rule_feats"])
        c, _ = v(b["frames"], 1 - b["rule_feats"])
    assert torch.allclose(a, c)
    f = AnticipationNet("film", T=4, pretrained=False).eval()
    with torch.no_grad():
        f.rules.rho[-1].weight.normal_()  # leave the identity initialisation
        a, _ = f(b["frames"], b["rule_feats"])
        c, _ = f(b["frames"], 1 - b["rule_feats"])
    assert not torch.allclose(a, c)


def test_position_only_depends_on_its_own_window():
    """Changing a frame after position j must not change the prediction at j (causality)."""
    m = AnticipationNet("rule", T=4, pretrained=False).eval()
    b = batch()
    with torch.no_grad():
        a, _ = m(b["frames"], b["rule_feats"])
        fr = b["frames"].clone()
        fr[:, -1] = 0  # last frame belongs only to the last position's window
        c, _ = m(fr, b["rule_feats"])
    assert torch.allclose(a[:, :-1], c[:, :-1], atol=1e-5) and not torch.allclose(a[:, -1], c[:, -1])
