"""

Goal iof this file is to produce a timespamped curve for each topic.

The curve must be PIT and exactly as it would be if the user had practiced the topic at that time.

It must use the same logic as the AdaptiveLearningSystem. to generate the curve values.

WE SHOULD NEVER WRITE TO THE DB.
"""

from collections import defaultdict
from datetime import timezone
from typing import List

import networkx as nx
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from adaptive_learning.curves.powerlaw import PowerLawCurve
from adaptive_learning.database import Database
from adaptive_learning.models import ProblemResult, ProblemSet
from adaptive_learning.services.forgetting_curve import ForgettingCurveService
from adaptive_learning.services.topic_extraction import TopicExtractionService
from adaptive_learning.services.update_strategies import MultiHopPropagationStrategy

load_dotenv()


class RebuildPitCurveDatabase(Database):
    def load_problem_sets(self) -> List[ProblemSet]:
        """Get all problem sets with their problems and results."""
        outstanding_problem_set = self.outstanding_problem_set()
        with self._get_connection() as conn:
            # Get all problem sets
            cursor = conn.execute(
                """
                SELECT problem_set_id, created_dt
                FROM problem_sets
                ORDER BY created_dt ASC
                """
            )

            problem_sets = []
            for row in cursor.fetchall():
                problem_set_id, created_dt = row
                if (
                    outstanding_problem_set
                    and problem_set_id == outstanding_problem_set.problem_set_id
                ):
                    continue

                # Load problems for this set
                cursor = conn.execute(
                    """
                    SELECT p.problem_id, p.problem_set_id, p.topic_name, p.question, 
                           p.solution, p.time_to_solve, p.difficulty, p.topic_last_practiced_at,
                           (SELECT GROUP_CONCAT(pt.topic_id) 
                            FROM problem_topics pt 
                            WHERE pt.problem_id = p.problem_id) as topic_ids
                    FROM problems p
                    WHERE p.problem_set_id = ?
                    """,
                    (problem_set_id,),
                )
                problems = [self._row_to_problem(row) for row in cursor.fetchall()]

                # Load results for this set
                cursor = conn.execute(
                    """
                    SELECT pr.problem_id, pr.topic_id, pr.outcome, pr.timestamp
                    FROM practice_results pr
                    JOIN problems p ON pr.problem_id = p.problem_id
                    WHERE p.problem_set_id = ?
                    ORDER BY pr.timestamp ASC
                    """,
                    (problem_set_id,),
                )
                results = [
                    ProblemResult(
                        problem_id=row["problem_id"],
                        topic_id=row["topic_id"],
                        outcome=row["outcome"],
                        timestamp=row["timestamp"],
                    )
                    for row in cursor.fetchall()
                ]

                problem_sets.append(
                    ProblemSet(
                        problem_set_id=problem_set_id,
                        problems=problems,
                        results=results,
                        created_dt=created_dt,
                    )
                )

            for problem_set in problem_sets:
                print(
                    f"problem set {problem_set.problem_set_id} has {len(problem_set.results)} results"
                )

            sorted_problem_sets = sorted(problem_sets, key=lambda x: x.created_dt)
            return sorted_problem_sets


curve_service = ForgettingCurveService(
    MultiHopPropagationStrategy(max_hops=4, damping_factor=0.8),
    PowerLawCurve,
)
topic_service = TopicExtractionService()


def build_pit_graph(topics, prerequisites, timestamp) -> nx.DiGraph:
    pit_topics = [t for t in topics if t.created_dt <= timestamp]
    pit_topic_ids = [t.topic_id for t in pit_topics]
    pit_prerequisites = [
        p for p in prerequisites if p.prerequisite.topic_id in pit_topic_ids
    ]
    graph = topic_service.build_prerequisite_graph(pit_topics, pit_prerequisites)
    return graph


def get_pit_curve() -> pd.DataFrame:
    values = []
    read_only_db = RebuildPitCurveDatabase("file:learning.db?mode=ro", uri=True)

    all_problem_sets = read_only_db.load_problem_sets()

    # get all topics
    topics = read_only_db.load_topics()

    # clear out the curve metadata so each topic starts fresh
    # reset the last practice time to the topic creation time
    true_topics = read_only_db.load_topics()
    true_prerequisites = read_only_db.load_prerequisites()
    for topic in true_topics:
        topic.curve_state = {}
        topic.last_practice_time = topic.created_dt

    starting_date = min(topic.created_dt for topic in topics)

    # get date range range from starting day to today + 30 days
    date_range = pd.date_range(
        starting_date,
        pd.Timestamp.now(tz=timezone.utc) + pd.Timedelta(days=20),
        freq="3H",
    )

    # for each 3-hour interval, get curve values for each topic
    # if there is a problem set for that day, use the problem set to mutate the curve metadata
    # once everything is done for a problem set then update last time for the topics with questions in the problem set

    for timestamp in tqdm(date_range, desc="Processing 3-hour intervals"):
        # is there a problem set within this 3-hour interval?
        problem_sets = [
            ps
            for ps in all_problem_sets
            if timestamp <= ps.created_dt < timestamp + pd.Timedelta(hours=3)
        ]

        if len(problem_sets) > 0:
            print(f"Found {len(problem_sets)} problem sets for {timestamp}")

        # assert len(problem_set) == 1
        # problem_set = problem_set[0]

        if problem_sets:
            for problem_set in problem_sets:
                g = build_pit_graph(
                    true_topics, true_prerequisites, problem_set.created_dt
                )
                # Process problems grouped by problem_id, stratifying by outcome
                problem_results = defaultdict(list[ProblemResult])
                for result in problem_set.results:
                    problem_results[result.problem_id].append(result)

                # Sort problems by their earliest result timestamp
                problems_with_timestamps = []
                for problem in problem_set.problems:
                    if problem.problem_id in problem_results:
                        earliest_timestamp = min(
                            r.timestamp for r in problem_results[problem.problem_id]
                        )
                        problems_with_timestamps.append((problem, earliest_timestamp))

                problems_with_timestamps.sort(key=lambda x: x[1])

                for problem, _ in problems_with_timestamps:
                    results = problem_results[problem.problem_id]
                    answer_timestamp = results[0].timestamp
                    all_updated_topics = []

                    # Stratify by outcome and update in batches
                    for outcome in [0, 1]:
                        topic_ids = [
                            r.topic_id for r in results if r.outcome == outcome
                        ]
                        if topic_ids:
                            updated_topics = curve_service.update_after_practice(
                                topic_ids, outcome, g, true_topics, answer_timestamp
                            )
                            all_updated_topics.extend(updated_topics)

                    # Update last practice time for practiced topics (after both outcomes)
                    practiced_ids = set(r.topic_id for r in results)
                    for topic in all_updated_topics:
                        if topic.topic_id in practiced_ids:
                            topic.last_practice_time = answer_timestamp

                    # Replace topics in true_topics list
                    topic_dict = {t.topic_id: t for t in true_topics}
                    topic_dict.update({t.topic_id: t for t in all_updated_topics})
                    true_topics = list(topic_dict.values())

        # get the curve value for each topic
        for topic in true_topics:
            if topic.created_dt > timestamp:
                continue

            curve = curve_service.curve_class.from_topic(topic)
            days_since = (timestamp - topic.last_practice_time).total_seconds() / (
                60 * 60 * 24
            )
            days_since = max(
                days_since, 1e-6
            )  # if days_since is 0 neg because of the processing, set it to 1e-6
            recall = curve.predict_recall(days_since)
            values.append(
                {
                    "topic_id": topic.topic_id,
                    "topic_name": topic.name,
                    "timestamp": timestamp,
                    "recall": recall,
                }
            )

    df = pd.DataFrame(values)
    return df


if __name__ == "__main__":
    # python -m usage.rebuild_curve_pit
    df = get_pit_curve()

    print("Loading dtale...")
    import dtale

    d = dtale.show(df, open_browser=False)
    print(f"Dtale running at: {d._url}")
    input("Press Enter to stop the dtale server...")
