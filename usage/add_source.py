# python -m usage.add_source --name "Lecture Title" --path /path/to/content.md

import argparse
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from adaptive_learning.database import Database
from adaptive_learning.main import AdaptiveLearningSystem


def main():
    parser = argparse.ArgumentParser(
        description="Add lecture content to adaptive learning system"
    )
    parser.add_argument("--name", "-n", required=True, help="Lecture name/title")
    parser.add_argument(
        "--path",
        "-p",
        required=True,
        type=Path,
        help="Path to markdown content file",
    )

    args = parser.parse_args()

    load_dotenv()
    system = AdaptiveLearningSystem(Database())

    if not args.path.exists():
        logger.error(f"Content file not found: {args.path}")
        return 1

    logger.info(f"Adding content: {args.name} from {args.path}")
    system.add_content(str(args.path), args.name)
    logger.info("Content added successfully")

    return 0


if __name__ == "__main__":
    exit(main())
