"""CPU test with synthetic inputs. No pretrained weights or images needed."""

import torch
from models import network, TinyUNetRefiner
from models.gate import mask


def main():
    torch.set_num_threads(2)
    torch.manual_seed(43)
    image, coarse = torch.randn(1, 3, 32, 40), torch.rand(1, 1, 32, 40)
    for head, expected in [
        (network("R1", 43), 29122),
        (network("Unit", 43), 29122),
        (TinyUNetRefiner(), 30002),
    ]:
        count = sum(p.numel() for p in head.parameters())
        assert count == expected
        seen = []
        hook = head.register_forward_hook(lambda m, x, y: seen.append(tuple(y.shape)))
        assert not mask(image, coarse, 0.4, 0.4, 0.5, head).any() and not seen
        out = mask(image, coarse, 0.41, 0.4, 0.5, head, crop=(2, 2, 28, 36), size=(42, 54))
        hook.remove()
        assert seen == [(1, 2, 32, 40)] and out.shape == (42, 54)
        print(
            getattr(head, "enc1", None) is not None
            and "Tiny U-Net"
            or f"CNN d3={head[6].dilation}",
            count,
            "OK",
        )
    assert torch.equal(mask(image, coarse, 1, 0, 0.5), coarse[0, 0] > 0.5)


if __name__ == "__main__":
    main()
