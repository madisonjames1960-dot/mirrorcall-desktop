"""Entry point used when MirrorCall is packaged as MirrorCall.exe."""
import multiprocessing
import sys

from mirrorcall.__main__ import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
