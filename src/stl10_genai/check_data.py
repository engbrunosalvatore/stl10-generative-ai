"""Verifica il caricamento di STL10 e la disponibilità del dispositivo."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    import torch
    import torchvision

    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}")
    print(f"STL10 root: {args.data_root}")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("PyTorch non vede una GPU CUDA nel job.")
        torch.ones(1, device="cuda").item()
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    for split in ("train", "test"):
        dataset = torchvision.datasets.STL10(
            root=args.data_root, split=split, download=False
        )
        image, label = dataset[0]
        print(f"{split} {len(dataset)} {image.size} classe={label}")


if __name__ == "__main__":
    main()
