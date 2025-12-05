# uv run fastmcp run mcp/server.py --transport http --host localhost --port 8000

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastmcp import FastMCP
from nanoid import generate

sys.path.append(str(Path(__file__).parent.parent))

from adaptive_learning.database import Database
from adaptive_learning.main import AdaptiveLearningSystem
from adaptive_learning.models import Problem, ProblemSet

# Initialize MCP server
mcp = FastMCP("Adaptive Learning")

# Global cache for session topics
SESSION_CACHE = {}

# Database path
DB_PATH = Path(__file__).parent.parent / "learning.db"


class ChatDatabase(Database):
    """Extended database with problem_set_exists check."""

    def problem_set_exists(self, problem_set_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT 1 FROM problem_sets WHERE problem_set_id = ?", (problem_set_id,)
            )
            return cursor.fetchone() is not None

    def add_problem_to_problem_set(self, problem_set_id: str, problem: Problem):
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO problems (problem_id, problem_set_id, topic_name,
                                    question, solution, time_to_solve, difficulty,
                                    topic_last_practiced_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._problem_to_row(problem, problem_set_id),
            )
            for topic_id in problem.topic_ids:
                conn.execute(
                    "INSERT INTO problem_topics (problem_id, topic_id) VALUES (?, ?)",
                    (problem.problem_id, topic_id),
                )


@mcp.tool(output_schema=None)
def get_review_session_topics(session_id: str | None = None) -> dict:
    """
    Get topics for a review session. This tool will will create a new session if no session id is provided.
    """
    if session_id and session_id not in SESSION_CACHE:
        raise ValueError(
            f"Session id {session_id} was provided but not found in cache. "
            + "Ensure that you are using the correct session id."
        )

    session_id = session_id or generate(size=6)

    # Check cache first
    if session_id in SESSION_CACHE:
        return SESSION_CACHE[session_id]

    db = ChatDatabase(DB_PATH)
    learning_system = AdaptiveLearningSystem(db)

    topic_clusters = learning_system.get_topics_to_review()

    if not topic_clusters:
        result = {
            "session_id": session_id,
            "session_date": datetime.now().strftime("%Y-%m-%d"),
            "topics": [],
        }
        SESSION_CACHE[session_id] = result
        return result

    # Take only the FIRST cluster
    cluster = topic_clusters[0]

    topics = []
    for topic in cluster.topics:
        history = db.get_questions_for_topic(topic.topic_id, limit=5)

        topics.append(
            {
                "topic_id": topic.topic_id,
                "name": topic.name,
                "description": topic.description,
                "watched_lecture_on": topic.created_dt.strftime("%Y-%m-%d"),
                "source_name": f"Source {topic.source_id}",
                "review_history": [
                    {
                        "date": h.result.timestamp.strftime("%Y-%m-%d"),
                        "outcome": "correct" if h.result.outcome == 1 else "incorrect",
                        "question": h.problem.question,
                    }
                    for h in history
                ],
            }
        )

    result = {
        "session_id": session_id,
        "session_date": datetime.now().strftime("%Y-%m-%d"),
        "topics": topics,
    }
    SESSION_CACHE[session_id] = result
    return result


@mcp.tool(
    description="Record the users answer to a question for a topic.", output_schema=None
)
def record_answer(
    session_id: str,
    topic_ids: Annotated[
        list[str],
        "The ids/id of the topics that the question is about. The ids are provided when the topics were introduced to you.",
    ],
    question_text: Annotated[str, "The full text of the question you came up with."],
    correct: Annotated[bool, "Whether the user's answer was correct."],
    solution: Annotated[str, "The correct solution/answer to the question."],
    notes: Annotated[
        str, "Notes about the user's answer that would be relevant to future reviews."
    ] = "",
) -> dict:
    """Record the users answer to a question for a topic.
    Returns:
        dict: Success status, problem_id, and confirmation message
    """
    db = ChatDatabase(DB_PATH)
    learning_system = AdaptiveLearningSystem(db)

    # Create problem set if it doesn't exist
    if not db.problem_set_exists(session_id):
        problem_set = ProblemSet(
            problem_set_id=session_id,
            problems=[],
            results=[],
            created_dt=datetime.now(timezone.utc),
        )
        db.save_problem_set(problem_set)

    # Load topics for name mapping
    topics = db.load_topics()
    topic_map = {topic.topic_id: topic for topic in topics}

    # Generate unique problem ID
    problem_id = generate(size=6)

    # Create the problem
    new_problem = Problem(
        problem_id=problem_id,
        topic_ids=topic_ids,
        topic_name=", ".join(
            topic_map[topic_id].name for topic_id in topic_ids if topic_id in topic_map
        ),
        question=question_text,
        solution=solution,
        time_to_solve=0,
        difficulty="adaptive",
        topic_last_practiced_at=datetime.now(timezone.utc),
    )

    # Add problem to problem set
    db.add_problem_to_problem_set(session_id, new_problem)

    # Record the answer and update curves
    learning_system.answer_question(problem_id, correct)

    return {
        "success": True,
        "problem_id": problem_id,
        "session_id": session_id,
        "message": f"Recorded {'correct' if correct else 'incorrect'} answer for problem {problem_id}",
    }


if __name__ == "__main__":
    # Run the MCP server
    mcp.run(transport="http", host="localhost", port=8000)
