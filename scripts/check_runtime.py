import platform
import sys


def main() -> None:
    version = sys.version_info
    print(f"Python: {platform.python_version()}")
    if version.major != 3 or version.minor != 11:
        raise SystemExit(
            "This project is tested for Python 3.11. "
            "Create the environment with: py -3.11 -m venv .venv"
        )
    print("Runtime check passed.")


if __name__ == "__main__":
    main()
