"""
Database layer for the adaptive learning system.
Handles persistence of topics, prerequisites, problems, and practice results.
"""

import json
import sqlite3
from pathlib import Path
from typing import List, Optional

from adaptive_learning.models import (
    Prerequisite,
    Problem,
    ProblemResult,
    ProblemSet,
    Source,
    Topic,
    TopicProblemHistory,
)


class Database:
    """Database interface for the adaptive learning system."""

    def __init__(self, db_path: str = "learning.db", **kwargs):
        """Initialize database connection."""
        self.db_path = db_path
        self.connection_kwargs = kwargs
        self._init_db()

    def _init_db(self, **kwargs):
        """Initialize database and create tables if they don't exist."""
        schema_path = Path(__file__).parent / "schema.sql"
        with self._get_connection() as conn:
            with open(schema_path, "r") as f:
                conn.executescript(f.read())

    def _get_connection(self):
        """Get database connection with proper settings."""
        conn = sqlite3.connect(self.db_path, **self.connection_kwargs)
        conn.execute("PRAGMA foreign_keys = ON")  # Enable foreign key constraints
        conn.row_factory = sqlite3.Row  # Return dict-like objects instead of tuples
        return conn

    # Loading methods
    def load_topics(self) -> List[Topic]:
        """Load all topics from database."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                WITH completed_problem_sets AS (
                    -- Find problem sets where all problems have been answered
                    SELECT ps.problem_set_id
                    FROM problem_sets ps
                    WHERE NOT EXISTS (
                        SELECT 1 
                        FROM problems p 
                        WHERE p.problem_set_id = ps.problem_set_id 
                        AND NOT EXISTS (
                            SELECT 1 
                            FROM practice_results pr 
                            WHERE pr.problem_id = p.problem_id
                        )
                    )
                ),
                last_completion_per_topic AS (
                    -- Get the last completion time per topic
                    SELECT pr.topic_id, max(pr.timestamp) as last_practice_time
                    FROM practice_results pr
                    JOIN problems p ON pr.problem_id = p.problem_id
                    WHERE p.problem_set_id in (SELECT problem_set_id from completed_problem_sets)
                    GROUP BY pr.topic_id
                )
                SELECT t.topic_id, t.name, t.description, t.source_id, t.created_dt, 
                       t.curve_state,
                       COALESCE(lpt.last_practice_time, t.created_dt) as last_practice_time
                FROM topics t
                LEFT JOIN last_completion_per_topic lpt ON t.topic_id = lpt.topic_id
            """
            )
            return [self._row_to_topic(row) for row in cursor.fetchall()]

    def load_prerequisites(self) -> List[Prerequisite]:
        """Load all prerequisites from database."""
        topics = self.load_topics()
        topic_map = {topic.topic_id: topic for topic in topics}

        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT prerequisite_topic_id, dependent_topic_id, strength
                FROM prerequisites
                """
            )

            prerequisites = []
            for row in cursor.fetchall():
                prereq_topic = topic_map[row["prerequisite_topic_id"]]
                dep_topic = topic_map[row["dependent_topic_id"]]

                if prereq_topic and dep_topic:
                    prerequisites.append(
                        Prerequisite(
                            prerequisite=prereq_topic,
                            dependent=dep_topic,
                            strength=row["strength"],
                        )
                    )

            return prerequisites

    def outstanding_problem_set(self) -> Optional[ProblemSet]:
        """Get problem set that has unanswered questions."""
        with self._get_connection() as conn:
            # Find most recent problem set with unanswered questions
            cursor = conn.execute(
                """
                SELECT ps.problem_set_id, ps.created_dt
                FROM problem_sets ps
                WHERE EXISTS (
                    SELECT 1 FROM problems p 
                    WHERE p.problem_set_id = ps.problem_set_id 
                    AND NOT EXISTS (
                        SELECT 1 FROM practice_results pr 
                        WHERE pr.problem_id = p.problem_id
                    )
                )
                ORDER BY ps.created_dt DESC
                LIMIT 1
            """
            )

            row = cursor.fetchone()
            if not row:
                return None

            problem_set_id, created_dt = row

            # Load all problems for this problem set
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

            # Load existing results for this problem set
            cursor = conn.execute(
                """
                SELECT pr.problem_id, pr.topic_id, pr.outcome, pr.timestamp
                FROM practice_results pr
                JOIN problems p ON pr.problem_id = p.problem_id
                WHERE p.problem_set_id = ?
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

            return ProblemSet(
                problem_set_id=problem_set_id,
                problems=problems,
                results=results,
                created_dt=created_dt,
            )

    def get_problem_by_id(self, problem_id: str) -> Optional[Problem]:
        """Get a specific problem by its ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT p.problem_id, p.problem_set_id, p.topic_name, p.question, 
                       p.solution, p.time_to_solve, p.difficulty, p.topic_last_practiced_at,
                       (SELECT GROUP_CONCAT(pt.topic_id) 
                        FROM problem_topics pt 
                        WHERE pt.problem_id = p.problem_id) as topic_ids
                FROM problems p
                WHERE p.problem_id = ?
            """,
                (problem_id,),
            )

            row = cursor.fetchone()
            return self._row_to_problem(row) if row else None

    def get_questions_for_topic(
        self, topic_id: str, limit: int = 10
    ) -> List[TopicProblemHistory]:
        """Get recent problems and their results for a topic (only attempted problems)."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT p.problem_id, p.problem_set_id, p.topic_name, p.question, 
                       p.solution, p.time_to_solve, p.difficulty, p.topic_last_practiced_at,
                       (SELECT GROUP_CONCAT(pt2.topic_id) 
                        FROM problem_topics pt2 
                        WHERE pt2.problem_id = p.problem_id) as topic_ids,
                       pr.outcome, pr.timestamp
                FROM problems p
                JOIN problem_topics pt ON p.problem_id = pt.problem_id
                JOIN practice_results pr ON p.problem_id = pr.problem_id AND pr.topic_id = ?
                WHERE pt.topic_id = ?
                ORDER BY p.problem_id DESC
                LIMIT ?
                """,
                (topic_id, topic_id, limit),
            )

            history = []
            for row in cursor.fetchall():
                problem = self._row_to_problem(row)
                result = ProblemResult(
                    problem_id=row["problem_id"],
                    topic_id=topic_id,
                    outcome=row["outcome"],
                    timestamp=row["timestamp"],
                )
                history.append(TopicProblemHistory(problem=problem, result=result))

            return history

    # Saving methods
    def save_source(self, source: Source) -> None:
        """Save new source to database."""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO sources (source_id, name, file_path, added_at)
                VALUES (?, ?, ?, ?)
            """,
                (source.source_id, source.name, source.file_path, source.added_at),
            )

    def save_topics(self, topics: List[Topic]) -> None:
        """Save new topics to database."""
        if not topics:
            return

        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO topics (topic_id, name, description, source_id, created_dt, curve_state)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                [self._topic_to_row(topic) for topic in topics],
            )

    def save_prerequisites(self, prerequisites: List[Prerequisite]) -> None:
        """Save new prerequisites to database."""
        if not prerequisites:
            return

        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO prerequisites (prerequisite_topic_id, dependent_topic_id, strength)
                VALUES (?, ?, ?)
            """,
                [
                    (p.prerequisite.topic_id, p.dependent.topic_id, p.strength)
                    for p in prerequisites
                ],
            )

    def save_problem_set(self, problem_set: ProblemSet) -> None:
        """Save problem set and all its problems to database."""
        with self._get_connection() as conn:
            # Save problem set
            conn.execute(
                """
                INSERT INTO problem_sets (problem_set_id, created_dt)
                VALUES (?, ?)
            """,
                (problem_set.problem_set_id, problem_set.created_dt),
            )

            # Save all problems and their topic relationships
            if problem_set.problems:
                # First save problems
                conn.executemany(
                    """
                    INSERT INTO problems (problem_id, problem_set_id, topic_name, 
                                        question, solution, time_to_solve, difficulty, 
                                        topic_last_practiced_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    [
                        self._problem_to_row(problem, problem_set.problem_set_id)
                        for problem in problem_set.problems
                    ],
                )

                # Then save problem-topic relationships
                topic_relationships = []
                for problem in problem_set.problems:
                    for topic_id in problem.topic_ids:
                        topic_relationships.append((problem.problem_id, topic_id))

                if topic_relationships:
                    conn.executemany(
                        "INSERT INTO problem_topics (problem_id, topic_id) VALUES (?, ?)",
                        topic_relationships,
                    )

    def save_practice_result(
        self, problem_id: str, topic_id: str, outcome: int
    ) -> None:
        """Save practice result to database."""
        from datetime import datetime, timezone

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO practice_results (problem_id, topic_id, outcome, timestamp)
                VALUES (?, ?, ?, ?)
            """,
                (problem_id, topic_id, outcome, datetime.now(timezone.utc)),
            )

    # Updating methods
    def update_problem(self, problem: Problem) -> None:
        """Update problem in database (e.g., topic_last_practiced_at timestamp)."""
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE problems 
                SET topic_last_practiced_at = ?
                WHERE problem_id = ?
            """,
                (problem.topic_last_practiced_at, problem.problem_id),
            )

    def update_topic_curve_state(self, updated_topics: List[Topic]) -> None:
        """Update curve state for multiple topics."""
        if not updated_topics:
            return

        with self._get_connection() as conn:
            conn.executemany(
                """
                UPDATE topics 
                SET curve_state = ?
                WHERE topic_id = ?
            """,
                [
                    (
                        json.dumps(topic.curve_state),
                        topic.topic_id,
                    )
                    for topic in updated_topics
                ],
            )

    def delete_problem_set(self, problem_set_id: str) -> None:
        """Delete a problem set and all its problems if no problems have been answered."""
        with self._get_connection() as conn:
            # Check if any problems in this set have been answered
            cursor = conn.execute(
                """
                SELECT COUNT(*) as answered_count
                FROM practice_results pr
                JOIN problems p ON pr.problem_id = p.problem_id
                WHERE p.problem_set_id = ?
            """,
                (problem_set_id,),
            )

            answered_count = cursor.fetchone()["answered_count"]

            if answered_count > 0:
                raise ValueError(
                    f"Cannot delete problem set {problem_set_id}: {answered_count} problems have been answered"
                )

            # Delete problems first (due to foreign key constraints)
            conn.execute(
                "DELETE FROM problems WHERE problem_set_id = ?", (problem_set_id,)
            )

            # Delete problem set
            result = conn.execute(
                "DELETE FROM problem_sets WHERE problem_set_id = ?", (problem_set_id,)
            )

            if result.rowcount == 0:
                raise ValueError(f"Problem set {problem_set_id} not found")

    # Helper methods for serialization
    def _topic_to_row(self, topic: Topic) -> tuple:
        """Convert Topic object to database row."""
        return (
            topic.topic_id,
            topic.name,
            topic.description,
            topic.source_id,
            topic.created_dt,
            json.dumps(topic.curve_state),
        )

    def _row_to_topic(self, row: sqlite3.Row) -> Topic:
        """Convert database row to Topic object."""
        from datetime import datetime

        return Topic(
            topic_id=row["topic_id"],
            name=row["name"],
            description=row["description"],
            source_id=row["source_id"],
            created_dt=datetime.fromisoformat(row["created_dt"]),
            last_practice_time=datetime.fromisoformat(row["last_practice_time"]),
            curve_state=json.loads(row["curve_state"]) if row["curve_state"] else {},
        )

    def _problem_to_row(self, problem: Problem, problem_set_id: str) -> tuple:
        """Convert Problem object to database row."""
        return (
            problem.problem_id,
            problem_set_id,
            problem.topic_name,
            problem.question,
            problem.solution,
            problem.time_to_solve,
            problem.difficulty,
            problem.topic_last_practiced_at,
        )

    def _row_to_problem(self, row: sqlite3.Row) -> Problem:
        """Convert database row to Problem object."""
        topic_ids_str = row["topic_ids"]
        assert topic_ids_str, f"Problem {row['problem_id']} has no associated topics"

        return Problem(
            problem_id=row["problem_id"],
            topic_ids=topic_ids_str.split(","),
            topic_name=row["topic_name"],
            question=row["question"],
            solution=row["solution"],
            time_to_solve=row["time_to_solve"],
            difficulty=row["difficulty"],
            topic_last_practiced_at=row["topic_last_practiced_at"],
        )
