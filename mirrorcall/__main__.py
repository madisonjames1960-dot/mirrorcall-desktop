"""Start the MirrorCall desktop app:  python -m mirrorcall"""
import sys


def main() -> int:
    if "--selfcheck" in sys.argv:
        from .selfcheck import run as selfcheck
        i = sys.argv.index("--selfcheck")
        nxt = sys.argv[i + 1] if len(sys.argv) > i + 1 else None
        out = nxt if nxt and not nxt.startswith("--") else None
        return selfcheck(out, with_camera="--camera" in sys.argv)
    if "--benchmark" in sys.argv:
        from .benchmark import main as bench_main
        return bench_main()
    from .ui.app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
