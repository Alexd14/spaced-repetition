import random
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template
from loguru import logger

from adaptive_learning.database import Database
from adaptive_learning.main import AdaptiveLearningSystem
from ui.ui_database import UIDatabase
from usage.rebuild_curve_pit import get_pit_curve

load_dotenv()

app = Flask(__name__)

db = Database(Path(__file__).parent.parent / "learning.db")
ui_db = UIDatabase(Path(__file__).parent.parent / "learning.db")
learning_system = AdaptiveLearningSystem(db)


@app.route("/")
def problems():
    problem_set = learning_system.get_daily_practice()

    if not problem_set.problems:
        return render_template("problems.html", problems=[], problem_set_id=None)

    shuffled_problems = problem_set.problems.copy()
    random.seed(problem_set.problem_set_id)
    random.shuffle(shuffled_problems)

    total_minutes = sum(problem.time_to_solve for problem in shuffled_problems)
    hours = total_minutes // 60
    minutes = total_minutes % 60
    time_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"

    answered_problem_ids = {result.problem_id for result in problem_set.results}
    problem_outcomes = {
        result.problem_id: result.outcome for result in problem_set.results
    }

    return render_template(
        "problems.html",
        problems=shuffled_problems,
        problem_set_id=problem_set.problem_set_id,
        total_time=time_str,
        answered_problem_ids=answered_problem_ids,
        problem_outcomes=problem_outcomes,
    )


@app.route("/answer/<problem_id>/<int:correct>", methods=["POST"])
def answer_problem(problem_id, correct):
    try:
        is_correct = bool(correct)
        learning_system.answer_question(problem_id, is_correct)
        return jsonify(
            {"status": "success", "result": "correct" if is_correct else "incorrect"}
        )
    except Exception as e:
        logger.exception(f"Error in answer_problem: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/graph")
def graph():
    # TODO: The graph colors shuld be time untill next practice
    nx_graph = learning_system.graph

    def memory_to_color(strength):
        cmap = plt.get_cmap("RdYlGn")
        rgba = cmap(strength)
        r = int(round(rgba[0] * 255))
        g = int(round(rgba[1] * 255))
        b = int(round(rgba[2] * 255))
        return f"#{r:02x}{g:02x}{b:02x}"

    nodes = []
    edges = []

    # Generate time series data
    df = get_pit_curve()

    # time_series_data = (
    #     df.assign(timestamp=lambda x: x["timestamp"].apply(lambda x: x.isoformat()))
    #     .assign(recall=lambda x: x["recall"].astype(float))
    #     .set_index("topic_name")
    #     .to_dict(orient="index")
    # )
    time_series_data = {}
    for _, row in df.iterrows():
        topic_name = row["topic_name"]
        if topic_name not in time_series_data:
            time_series_data[topic_name] = []
        time_series_data[topic_name].append(
            {"timestamp": row["timestamp"].isoformat(), "recall": float(row["recall"])}
        )

    for node_name in nx_graph.nodes():
        node_data = nx_graph.nodes[node_name]
        topic = node_data.get("original_object")

        memory_strength = learning_system.curve_service.predict_recall_for_topic(topic)
        last_practice = topic.last_practice_time.isoformat()
        next_practice = learning_system.curve_service.get_next_practice_time(
            topic, learning_system.recall_threshold
        )
        next_practice = max(datetime.now(timezone.utc), next_practice).isoformat()

        nodes.append(
            {
                "id": node_name,
                "label": node_name,
                "memory_strength": memory_strength,
                "last_practice": last_practice,
                "next_practice": next_practice,
                "color": memory_to_color(memory_strength),
            }
        )

    for from_node, to_node, edge_data in nx_graph.edges(data=True):
        strength = edge_data.get("strength")
        edges.append(
            {
                "from": from_node,
                "to": to_node,
                "label": f"{strength:.2f}",
                "width": strength * 3,
            }
        )

    # Legend colors using the same function for consistency
    legend_colors = {
        "red": memory_to_color(0.0),
        "yellow": memory_to_color(0.5),
        "green": memory_to_color(1.0),
    }

    # Get next topic clusters scheduled for review
    topic_clusters_to_review = learning_system.get_topics_to_review()
    scheduled_clusters = []
    for cluster in topic_clusters_to_review:
        cluster_topics = [{"name": topic.name} for topic in cluster.topics]
        scheduled_clusters.append(cluster_topics)

    # Calculate review counts from existing nodes data
    now = datetime.now(timezone.utc)
    today_count = sum(
        1
        for node in nodes
        if datetime.fromisoformat(node["next_practice"]) <= now + timedelta(days=1)
    )
    three_days_count = sum(
        1
        for node in nodes
        if datetime.fromisoformat(node["next_practice"]) <= now + timedelta(days=3)
    )
    week_count = sum(
        1
        for node in nodes
        if datetime.fromisoformat(node["next_practice"]) <= now + timedelta(days=7)
    )

    return render_template(
        "graph.html",
        nodes=nodes,
        edges=edges,
        time_series_data=time_series_data,
        legend_colors=legend_colors,
        scheduled_clusters=scheduled_clusters,
        today_count=today_count,
        three_days_count=three_days_count,
        week_count=week_count,
    )


@app.route("/topics")
def topics():
    """Display all topics organized by source."""
    sources_with_topics = ui_db.get_sources_with_topics()
    return render_template("topics.html", sources_with_topics=sources_with_topics)


if __name__ == "__main__":
    app.run(debug=True, port=5001, host="127.0.0.1")
