"""
Update Strategies and Events for Forgetting Curve Management

Defines pluggable strategies for how learning updates propagate between topics
and the events that represent individual curve update operations.
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

import networkx as nx
from pydantic.dataclasses import dataclass

from adaptive_learning.models import Topic


@dataclass(kw_only=True)
class UpdateEvent:
    """Represents an answer to a question"""

    topic_id: str
    outcome: int
    # 1.0 means no damping, 0.0 means full damping, i.e. no learning
    learning_rate_damping: float
    days_since: float


class UpdateStrategy(ABC):
    """Abstract base class for forgetting curve update strategies."""

    @abstractmethod
    def calculate_updates(
        self,
        primary_topics: List[Topic],
        outcome: int,
        graph: nx.DiGraph,
        current_time: datetime,
    ) -> List[UpdateEvent]:
        """
        Calculate topics that should be updated based on the answer to a single question covering one or more topics.

        Args:
            primary_topics: List of topics that were directly practiced in the question
            outcome: 1 if correct, 0 if incorrect
            graph: NetworkX DiGraph with prerequisite relationships
            current_time: Current datetime for calculating individual days_since for each topic

        Returns:
            List of UpdateEvents for all topics that should be updated (including propagation)
        """
        raise NotImplementedError


class MultiHopPropagationStrategy(UpdateStrategy):
    """Update strategy that propagates learning to multi-hop prerequisites with path strength decay."""

    def __init__(
        self, max_hops: int = 3, damping_factor: float = 1.0, min_strength: float = 0.0
    ):
        self.max_hops = max_hops
        self.damping_factor = damping_factor
        self.min_strength = min_strength

    def _get_path_strength(
        self, source: str, target: str, graph: nx.DiGraph, path_length: int
    ) -> float:
        """Calculate strength by multiplying edge weights along shortest path."""
        if path_length == 1:
            return graph[target][source].get("strength", 0)

        # Find shortest path and multiply edge strengths
        path = nx.shortest_path(graph.reverse(), source, target)
        strength = 1.0
        for i in range(len(path) - 1):
            edge_strength = graph[path[i + 1]][path[i]].get("strength")
            assert edge_strength is not None
            strength *= edge_strength
        return strength

    def calculate_updates(
        self,
        primary_topics: List[Topic],
        outcome: int,
        graph: nx.DiGraph,
        current_time: datetime,
    ) -> List[UpdateEvent]:
        events_for_topics = defaultdict(list)
        primary_topic_names = {topic.name for topic in primary_topics}

        for primary_topic in primary_topics:
            primary_days_since = (
                current_time - primary_topic.last_practice_time
            ).total_seconds() / (60 * 60 * 24)
            events_for_topics[primary_topic.topic_id].append(
                UpdateEvent(
                    topic_id=primary_topic.topic_id,
                    outcome=outcome,
                    learning_rate_damping=1.0,
                    days_since=primary_days_since,
                )
            )

            # Find all reachable prerequisites within max_hops
            paths = nx.single_source_shortest_path_length(
                graph.reverse(), primary_topic.name, cutoff=self.max_hops
            )

            for prereq_name, path_length in paths.items():
                if prereq_name in primary_topic_names:  # Skip all primary topics
                    continue

                path_strength = self._get_path_strength(
                    primary_topic.name, prereq_name, graph, path_length
                )
                scaled_strength = path_strength * self.damping_factor

                if scaled_strength >= self.min_strength:
                    # Get prerequisite topic object to calculate its individual days_since
                    prereq_topic = graph.nodes[prereq_name]["original_object"]

                    events_for_topics[prereq_topic.topic_id].append(
                        UpdateEvent(
                            topic_id=prereq_topic.topic_id,
                            outcome=outcome,
                            learning_rate_damping=scaled_strength,
                            days_since=primary_days_since,
                        )
                    )

        return self._aggregate_update_events(events_for_topics)

    def _aggregate_update_events(
        self, events_for_topics: Dict[str, List[UpdateEvent]]
    ) -> List[UpdateEvent]:
        """
        Aggregate update events that target the same topic.

        Args:
            events: All update events from multiple primary topics
            practiced_topic_ids: Set of topic IDs that were directly practiced

        Returns:
            Deduplicated list of update events with aggregated damping factors
        """
        aggregated = []
        for topic_id, topic_events in events_for_topics.items():
            # Average damping factors for propagated updates
            damping = min(sum(e.learning_rate_damping for e in topic_events), 1.0)

            # average days_since for propagated updates
            days_since = sum(e.days_since for e in topic_events) / len(topic_events)

            aggregated.append(
                UpdateEvent(
                    topic_id=topic_id,
                    outcome=topic_events[0].outcome,  # Same for all
                    learning_rate_damping=damping,
                    days_since=days_since,
                )
            )

        return aggregated
