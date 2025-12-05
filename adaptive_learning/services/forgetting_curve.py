"""
Forgetting Curve Service with Flexible Update Strategies

Manages forgetting curves for topics with pluggable update strategies
for different propagation approaches (direct only, prerequisite propagation, etc.)
"""

from datetime import datetime, timezone
from typing import List, Optional

import networkx as nx

from adaptive_learning.curves.base import BaseForgettingCurve
from adaptive_learning.models import Topic
from adaptive_learning.services.update_strategies import UpdateStrategy


class ForgettingCurveService:
    """
    Service for managing forgetting curves with flexible update strategies.

    Handles curve updates, propagation, and recall prediction using
    the strategy pattern for different update approaches.
    """

    def __init__(
        self, update_strategy: UpdateStrategy, curve_class: BaseForgettingCurve
    ):
        self.update_strategy = update_strategy
        self.curve_class = curve_class

    def predict_recall_for_topic(self, topic: Topic) -> float:
        return self.curve_class.predict_recall_for_topic(topic)

    def get_next_practice_time(
        self, topic: Topic, practice_threshold: float
    ) -> datetime:
        return self.curve_class.get_next_practice_time(topic, practice_threshold)

    def update_after_practice(
        self,
        topic_ids: List[str],
        outcome: int,
        graph: nx.DiGraph,
        topics: List[Topic],
        current_time: datetime | None = None,
    ) -> List[Topic]:
        """
        Update forgetting curves after a practice session covering one or more topics.

        Args:
            topic_ids: List of topic IDs that were directly practiced
            outcome: 1 if correct, 0 if incorrect
            graph: NetworkX DiGraph with prerequisite relationships
            topics: All available topics
            current_time: Current datetime (defaults to now)

        Returns:
            List of all topics that were updated (including propagated updates)
        """
        if current_time is None:
            current_time = datetime.now(timezone.utc)
        else:
            assert current_time.tzinfo == timezone.utc, "current_time must be in UTC"

        # Convert topic_ids to Topic objects
        primary_topics = []
        for topic_id in topic_ids:
            topic = self._find_topic_by_id(topic_id, topics)
            assert topic is not None, f"Topic {topic_id} not found"
            primary_topics.append(topic)

        update_events = self.update_strategy.calculate_updates(
            primary_topics, outcome, graph, current_time
        )

        updated_topics = []
        for event in update_events:
            topic_to_update = self._find_topic_by_id(event.topic_id, topics)
            assert topic_to_update is not None
            self.curve_class.update_from_event(topic_to_update, event)
            updated_topics.append(topic_to_update)

        return updated_topics

    def _find_topic_by_id(self, topic_id: str, topics: List[Topic]) -> Optional[Topic]:
        """Find a topic by ID in the topics list."""
        for topic in topics:
            if topic.topic_id == topic_id:
                return topic
        return None
