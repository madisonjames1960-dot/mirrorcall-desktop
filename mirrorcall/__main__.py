"""Start the MirrorCall desktop app:  python -m mirrorcall"""
import sys


def main() -> int:
    if "--selfcheck" in sys.argv:
        from .selfcheck import run as selfcheck
        i = sys.argv.index("--selfcheck")
        nxt = sys.argv[i + 1] if len(sys.argv) > i + 1 else None
        out = nxt if nxt and not nxt.startswith("--") else None
        return selfcheck(out, with_camera="--camera" in sys.argv)
    for flag in ("--uitest", "--update-now", "--version"):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            nxt = sys.argv[i + 1] if len(sys.argv) > i + 1 else None
            out = nxt if nxt and not nxt.startswith("--") else None
            if flag == "--uitest":
                from .uitest import run as uitest
                return uitest(out)
            if flag == "--update-now":
                from .updates import cli_update_now
                return cli_update_now(out)
            from . import __version__
            if out:
                open(out, "w", encoding="utf-8").write(__version__)
            print(__version__)
            return 0
    from .ui.app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
