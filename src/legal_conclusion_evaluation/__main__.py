import asyncio
import json
import sys

from .config import EvaluationConfig
from .pipeline import run


def main() -> int:
    try:
        config = EvaluationConfig.from_env()
        print(f"Run {config.run_id} | Evaluation artifacts: {config.run_dir}", flush=True)
        summary = asyncio.run(run(config))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "input_validated" or summary["complete_score"] else 1


if __name__ == "__main__":
    sys.exit(main())
