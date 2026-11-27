"""Download the model weights into the local Hugging Face cache (same as `worldgen download`)."""
import argparse

from worldgen.download import PATTERNS, download

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="*", choices=sorted(PATTERNS))
    download(p.parse_args().only)
