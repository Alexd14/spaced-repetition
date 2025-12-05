# python -m usage.delete_problem_set XXXXX
import argparse
from adaptive_learning.database import Database
from loguru import logger

parser = argparse.ArgumentParser(description="Delete an unanswered problem set")
parser.add_argument(
    "problem_set_id",
    help="Problem set ID to delete (fails if any problems answered)",
    nargs="?",
)
args = parser.parse_args()

db = Database()

if not args.problem_set_id:
    problem_set = db.outstanding_problem_set()
    if not problem_set:
        msg = "No problem set ID provided and no outstanding problem set found"
        logger.error(msg)
        raise Exception(msg)

    logger.info(f"Deleting problem set {problem_set.problem_set_id}")

    args.problem_set_id = problem_set.problem_set_id

db.delete_problem_set(args.problem_set_id)
logger.info(f"Deleted problem set {args.problem_set_id}")
