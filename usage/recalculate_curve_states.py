#!/usr/bin/env python3
"""
Recalculate all topic curve states from scratch using the new prerequisite graph.
# python -m usage.recalculate_curve_states
"""

from collections import defaultdict
from typing import List

import networkx as nx
from dotenv import load_dotenv
from tqdm import tqdm

from adaptive_learning.curves.powerlaw import PowerLawCurve
from adaptive_learning.database import Database
from adaptive_learning.models import ProblemResult, ProblemSet
from adaptive_learning.services.forgetting_curve import ForgettingCurveService
from adaptive_learning.services.topic_extraction import TopicExtractionService
from adaptive_learning.services.update_strategies import MultiHopPropagationStrategy

load_dotenv()


class RecalculateDatabase(Database):
    def load_problem_sets(self) -> List[ProblemSet]:
        """Get all completed problem sets with results."""
        outstanding = self.outstanding_problem_set()

        with self._get_connection() as conn:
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

                if outstanding and problem_set_id == outstanding.problem_set_id:
                    continue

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

                if results:
                    problem_sets.append(
                        ProblemSet(
                            problem_set_id=problem_set_id,
                            problems=problems,
                            results=results,
                            created_dt=created_dt,
                        )
                    )

            return problem_sets


topic_service = TopicExtractionService()


def build_pit_graph(topics, prerequisites, timestamp) -> nx.DiGraph:
    pit_topics = [t for t in topics if t.created_dt <= timestamp]
    pit_topic_ids = [t.topic_id for t in pit_topics]
    pit_prerequisites = [
        p for p in prerequisites if p.prerequisite.topic_id in pit_topic_ids
    ]
    graph = topic_service.build_prerequisite_graph(pit_topics, pit_prerequisites)
    return graph


def recalculate_curve_states():
    print("Recalculating curve states...")

    db = RecalculateDatabase()

    curve_service = ForgettingCurveService(
        MultiHopPropagationStrategy(max_hops=4, damping_factor=0.8),
        PowerLawCurve,
    )

    all_problem_sets = db.load_problem_sets()
    topics = db.load_topics()
    prerequisites = db.load_prerequisites()

    print(
        f"Found {len(all_problem_sets)} problem sets, {len(topics)} topics, {len(prerequisites)} prerequisites"
    )

    if not all_problem_sets:
        print("No completed problem sets found")
        return

    # Reset topics to fresh state
    for topic in topics:
        topic.curve_state = {}
        topic.last_practice_time = topic.created_dt

    all_problem_sets.sort(key=lambda x: x.created_dt)
    topic_by_id = {topic.topic_id: topic for topic in topics}

    # Replay all practice sessions
    total_problems = sum(len(ps.problems) for ps in all_problem_sets)

    with tqdm(total=total_problems, desc="Processing problems") as pbar:
        for problem_set in all_problem_sets:
            pit_graph = build_pit_graph(topics, prerequisites, problem_set.created_dt)

            # Group results by problem_id
            problem_results = defaultdict(list)
            for result in problem_set.results:
                problem_results[result.problem_id].append(result)

            # Sort problems by their earliest result timestamp
            problems_with_timestamps = []
            for problem in problem_set.problems:
                results = problem_results[problem.problem_id]
                earliest_timestamp = min(r.timestamp for r in results)
                problems_with_timestamps.append((problem, earliest_timestamp))

            problems_with_timestamps.sort(key=lambda x: x[1])

            for problem, _ in problems_with_timestamps:
                results = problem_results[problem.problem_id]
                timestamp = results[0].timestamp
                all_updated_topics = []

                # Stratify by outcome and update in batches
                for outcome in [0, 1]:
                    topic_ids = [r.topic_id for r in results if r.outcome == outcome]
                    if topic_ids:
                        updated_topics = curve_service.update_after_practice(
                            topic_ids, outcome, pit_graph, topics, timestamp
                        )
                        all_updated_topics.extend(updated_topics)

                # Update last practice time for practiced topics (after both outcomes)
                practiced_ids = set(r.topic_id for r in results)
                for topic in all_updated_topics:
                    if topic.topic_id in practiced_ids:
                        topic.last_practice_time = timestamp

                # Update topics in place
                for topic in all_updated_topics:
                    topic_by_id[topic.topic_id] = topic

                pbar.update(1)

    # Save to database
    topics_to_update = list(topic_by_id.values())
    db.update_topic_curve_state(topics_to_update)

    print(f"Updated {len(topics_to_update)} topics with curve states")


if __name__ == "__main__":
    recalculate_curve_states()
