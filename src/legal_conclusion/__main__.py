import asyncio
import json
import logging
import sys

from tqdm.contrib.logging import logging_redirect_tqdm

from .config import Config
from .pipeline import run


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = Config.from_env()
        print(f"Run {config.run_id} | Journal: {config.run_dir}", flush=True)
        with logging_redirect_tqdm():
            summary = asyncio.run(run(config))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
