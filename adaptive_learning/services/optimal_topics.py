"""
Optimal Topic Selection for Review

Selects optimal subset of topics for review that maximizes coverage of prerequisite relationships
through greedy approximation, prioritizing advanced topics that provide diagnostic information
about their prerequisites.

Algorithm Overview:
1. Filter topics that need review (P(recall) < threshold)
2. Calculate coverage weights for each candidate topic
3. Greedily select topics with highest marginal gain
4. Return priority-ordered list for review

Coverage Logic:
- Testing advanced topic X provides evidence about prerequisite Y
- Coverage flows backwards: advanced → prerequisite (not the reverse)
- Edge weights normalized to 0.0-1.0 represent strength of inference
"""

from abc import ABC, abstractmethod
from typing import Dict, List

import networkx as nx

from adaptive_learning.models import Topic, TopicCluster


class BaseTopicSelectionService(ABC):
    """
    Abstract base class for topic selection services.

    Defines the interface for algorithms that select which topics
    a student should review based on their current knowledge state.
    """

    @abstractmethod
    def get_optimal_topics_for_review(
        self,
        graph: nx.DiGraph,
        topics_needing_review: List[Topic],
    ) -> List[TopicCluster]:
        """
        Select optimal topic clusters from candidates that need review.

        Args:
            graph: NetworkX DiGraph with prerequisite relationships
            topics_needing_review: List of Topic objects that need review (already filtered)
            max_topic_clusters: Maximum number of topic clusters to select

        Returns:
            Ordered list of TopicClusters to review (highest priority first)
        """
        pass


class GreedyCoverageTopicService(BaseTopicSelectionService):
    """
    Greedy coverage algorithm for optimal topic selection.

    Uses a greedy approach to maximize coverage of prerequisite relationships,
    prioritizing advanced topics that provide the most diagnostic information
    about their prerequisites when tested.

    Algorithm:
    1. Filter topics needing review (P(recall) < threshold)
    2. Calculate prerequisite coverage for each candidate
    3. Greedily select topics with highest marginal coverage gain
    4. Return priority-ordered list for maximum learning efficiency
    """

    def __init__(
        self,
        max_topics: int,
        max_hops: int,
        basic_topics_first: bool = False,
    ):
        """
        Initialize the optimal topic selection service.

        Args:
            max_topics: Default maximum number of topics to select
            max_hops: Maximum number of hops for prerequisite coverage
        """
        self.max_topics = max_topics
        self.max_hops = max_hops
        self.basic_topics_first = basic_topics_first

    def _get_path_strength(
        self, source: str, target: str, graph: nx.DiGraph, path_length: int
    ) -> float:
        """
        Calculate strength by multiplying edge weights along shortest path.

        Args:
            source: Starting node (advanced topic)
            target: Target node (prerequisite)
            graph: NetworkX DiGraph
            path_length: Length of the shortest path

        Returns:
            Product of edge strengths along the path
        """
        if path_length == 1:
            # Direct connection
            return graph[target][source].get("strength", 0)

        # Find shortest path and multiply edge strengths
        path = nx.shortest_path(graph.reverse(), source, target)
        strength = 1.0
        for i in range(len(path) - 1):
            edge_strength = graph[path[i + 1]][path[i]].get("strength")
            assert edge_strength is not None
            strength *= edge_strength
        return strength

    def calculate_coverage_weights(
        self,
        topic_name: str,
        graph: nx.DiGraph,
        topics_needing_review: set,
    ) -> Dict[str, float]:
        """
        Calculate coverage weights for a topic using n-hop coverage.

        Args:
            topic_name: Name of the topic being tested
            graph: NetworkX DiGraph with prerequisite → dependent edges
            topics_needing_review: Set of topic names that need review
            max_hops: Maximum number of hops to consider for coverage

        Returns:
            Dict mapping topic_name → coverage_weight (only for topics needing review)
        """
        if self.basic_topics_first:
            graph = graph.reverse()

        coverage = {}

        assert topic_name in topics_needing_review
        coverage[topic_name] = 1.0

        # N-hop prerequisite coverage using full graph
        paths = nx.single_source_shortest_path_length(
            graph.reverse(), topic_name, cutoff=self.max_hops
        )

        for prereq, path_length in paths.items():
            # Only count coverage for topics that actually need review
            if prereq != topic_name and prereq in topics_needing_review:
                strength = self._get_path_strength(
                    topic_name, prereq, graph, path_length
                )
                if strength > 0:
                    coverage[prereq] = strength

        return coverage

    def separate_never_reviewed(
        self, topics: List[Topic]
    ) -> tuple[List[Topic], List[Topic]]:
        """
        Separate topics into never-reviewed and previously-reviewed.

        Args:
            topics: List of topics to separate

        Returns:
            Tuple of (never_reviewed_topics, previously_reviewed_topics)
        """
        never_reviewed = []
        previously_reviewed = []

        for topic in topics:
            if topic.last_practice_time == topic.created_dt:
                never_reviewed.append(topic)
            else:
                previously_reviewed.append(topic)

        return never_reviewed, previously_reviewed

    def calculate_all_coverage_weights(
        self, topics_needing_review: List[Topic], graph: nx.DiGraph
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate coverage weights for all topics at once.

        Args:
            topics_needing_review: List of Topic objects that need review
            graph: NetworkX DiGraph with prerequisite relationships

        Returns:
            Dict mapping topic_name → coverage_weights_dict
        """
        topics_needing_review_set = {topic.name for topic in topics_needing_review}
        coverage_sets = {}

        for topic in topics_needing_review:
            coverage_sets[topic.name] = self.calculate_coverage_weights(
                topic.name, graph, topics_needing_review_set
            )

        return coverage_sets

    def get_optimal_topics_for_review(
        self,
        graph: nx.DiGraph,
        topics_needing_review: List[Topic],
    ) -> List[TopicCluster]:
        """
        Select optimal topic clusters using greedy coverage algorithm.

        Args:
            graph: NetworkX DiGraph with edges from prerequisite → dependent
            topics_needing_review: List of Topic objects that need review (already filtered)
            max_topic_clusters: Maximum number of topic clusters to select (uses self.max_topics if None)

        Returns:
            Ordered list of TopicClusters to review (highest priority first)
        """
        candidates = topics_needing_review

        if not candidates:
            return []

        if len(candidates) <= self.max_topics:
            return [TopicCluster(topics=[topic]) for topic in candidates]

        # Step 1: Calculate coverage for each candidate
        coverage_sets = self.calculate_all_coverage_weights(candidates, graph)

        selected = []

        # Step 2: priortize topics that have not been reviewed yet
        never_reviewed, previously_reviewed = self.separate_never_reviewed(candidates)

        if len(never_reviewed) < self.max_topics:
            selected.extend(never_reviewed)
        else:
            # Find most central topics that have not yet been reviewed, reverse the graph
            working_graph = graph if self.basic_topics_first else graph.reverse()
            centrality = nx.pagerank(working_graph, weight="strength")
            never_reviewed.sort(key=lambda x: centrality[x.name], reverse=True)
            selected.extend(never_reviewed[: self.max_topics])

        # Step 3: Greedy selection
        if len(selected) < self.max_topics:
            selected.extend(
                self.greedy_selection(
                    self.max_topics - len(selected), candidates, coverage_sets
                )
            )

        # Convert selected topics to single-topic TopicClusters
        return [TopicCluster(topics=[topic]) for topic in selected]

    @staticmethod
    def greedy_selection(
        to_select: int,
        candidates: List[Topic],
        coverage_sets: Dict[str, Dict[str, float]],
    ) -> List[Topic]:
        selected = []
        current_coverage = {}  # topic_name → max_coverage_weight_achieved

        for _ in range(to_select):
            best_topic = None
            best_marginal_gain = 0

            for topic in candidates:
                if topic in selected:
                    continue

                coverage = coverage_sets[topic.name]

                # Calculate marginal gain
                marginal_gain = 0
                for covered_topic, weight in coverage.items():
                    current_weight = current_coverage.get(covered_topic, 0)
                    improvement = max(0, weight - current_weight)
                    marginal_gain += improvement

                if marginal_gain > best_marginal_gain:
                    best_topic = topic
                    best_marginal_gain = marginal_gain

            # If no positive gain, stop early
            if best_topic is None or best_marginal_gain <= 0:
                break

            # Add best topic to selection
            selected.append(best_topic)

            # Update current coverage with new maximum weights
            for covered_topic, weight in coverage_sets[best_topic.name].items():
                current_weight = current_coverage.get(covered_topic, 0)
                current_coverage[covered_topic] = max(current_weight, weight)

        return selected


class CentralityTopicService(BaseTopicSelectionService):
    """
    Centrality-based topic selection using edge strengths as weights.

    Prioritizes topics based on their weighted importance in the dependency graph.
    Edge strengths are used as weights in centrality calculations.
    """

    def __init__(
        self,
        max_topics: int = 5,
        centrality_method: str = "pagerank",
        prefer_advanced: bool = True,
    ):
        """
        Initialize the centrality-based topic selection service.

        Args:
            max_topics: Maximum number of topics to select
            centrality_method: "pagerank" or "weighted_degree"
            prefer_advanced: If True, prioritize advanced topics (default)
                            If False, prioritize foundational topics
        """
        self.max_topics = max_topics
        self.centrality_method = centrality_method
        self.prefer_advanced = prefer_advanced

    def get_optimal_topics_for_review(
        self,
        graph: nx.DiGraph,
        topics_needing_review: List[Topic],
    ) -> List[TopicCluster]:
        """
        Select optimal review units using weighted centrality.

        Args:
            graph: NetworkX DiGraph with prerequisite relationships
            topics_needing_review: List of Topic objects that need review

        Returns:
            Ordered list of TopicClusters to review (highest centrality first)
        """
        candidates = topics_needing_review

        if not candidates:
            return []

        if len(candidates) <= self.max_topics:
            return [TopicCluster(topics=[topic]) for topic in candidates]

        # Calculate weighted centrality scores
        topics_needing_review_set = {topic.name for topic in candidates}

        # Choose which graph to use for centrality calculation
        working_graph = graph if self.prefer_advanced else graph.reverse()

        if self.centrality_method == "pagerank":
            # Use edge strengths as weights in PageRank
            centrality = nx.pagerank(working_graph, weight="strength")
        elif self.centrality_method == "weighted_degree":
            # Calculate weighted in-degree (sum of incoming edge strengths)
            centrality = {}
            for topic_name in topics_needing_review_set:
                if topic_name in working_graph:
                    weighted_degree = 0
                    for predecessor in working_graph.predecessors(topic_name):
                        strength = working_graph[predecessor][topic_name].get(
                            "strength", 0
                        )
                        weighted_degree += strength
                    centrality[topic_name] = weighted_degree
                else:
                    centrality[topic_name] = 0.0
        else:
            raise ValueError(f"Unknown centrality method: {self.centrality_method}")

        # Sort topics by centrality score (highest first)
        candidates_with_scores = []
        for topic in candidates:
            score = centrality.get(topic.name, 0.0)
            candidates_with_scores.append((topic, score))

        candidates_with_scores.sort(key=lambda x: x[1], reverse=True)

        # Return top max_topics as single-topic TopicClusters
        selected = [topic for topic, score in candidates_with_scores[: self.max_topics]]
        return [TopicCluster(topics=[topic]) for topic in selected]


class LectureBasedTopicSelectionService(GreedyCoverageTopicService):
    """
    Lecture-based topic selection that groups topics by source lecture.

    Algorithm:
    1. Never-reviewed topics get absolute priority, grouped by lecture
    2. For remaining capacity, use greedy coverage scores aggregated by lecture
    3. Each selected lecture becomes a TopicCluster containing all topics from that lecture needing review
    """

    def __init__(
        self,
        max_topic_clusters: int,
        max_hops: int,
        basic_topics_first: bool = False,
    ):
        """
        Initialize the lecture-based topic selection service.

        Args:
            max_topic_clusters: Maximum number of lecture clusters to select
            max_hops: Maximum number of hops for prerequisite coverage (inherited)
            basic_topics_first: Whether to prioritize basic topics (inherited)
        """
        # Initialize parent with max_topics = large number since we'll handle limits differently
        super().__init__(
            max_topics=1000, max_hops=max_hops, basic_topics_first=basic_topics_first
        )
        self.max_topic_clusters = max_topic_clusters

    def get_optimal_topics_for_review(
        self,
        graph: nx.DiGraph,
        topics_needing_review: List[Topic],
    ) -> List[TopicCluster]:
        """
        Select optimal lecture clusters for review.

        Args:
            graph: NetworkX DiGraph with prerequisite relationships
            topics_needing_review: List of Topic objects that need review

        Returns:
            Ordered list of TopicClusters (one per selected lecture)
        """
        if not topics_needing_review:
            return []

        # WARN: Filtering out topics from lecture LSSiuU (Lecture 3.2)
        topics_needing_review = [
            topic for topic in topics_needing_review if topic.source_id != "LSSiuU"
        ]

        selected_clusters = []

        # Step 1: Handle never-reviewed topics (absolute priority)
        never_reviewed, previously_reviewed = self.separate_never_reviewed(
            topics_needing_review
        )

        if never_reviewed:
            never_reviewed_clusters = self._select_never_reviewed_lectures(
                never_reviewed, self.max_topic_clusters, topics_needing_review
            )
            selected_clusters.extend(never_reviewed_clusters)

        # Step 2: Handle remaining capacity with previously-reviewed topics using greedy scores
        remaining_capacity = self.max_topic_clusters - len(selected_clusters)
        if remaining_capacity > 0 and previously_reviewed:
            greedy_clusters = self._select_greedy_lectures(
                previously_reviewed, graph, remaining_capacity, topics_needing_review
            )
            selected_clusters.extend(greedy_clusters)

        return selected_clusters

    def _group_topics_by_lecture(self, topics: List[Topic]) -> Dict[str, List[Topic]]:
        """Group topics by their source_id (lecture)."""
        lecture_groups = {}
        for topic in topics:
            source_id = topic.source_id
            if source_id not in lecture_groups:
                lecture_groups[source_id] = []
            lecture_groups[source_id].append(topic)
        return lecture_groups

    def _select_never_reviewed_lectures(
        self,
        never_reviewed_topics: List[Topic],
        max_clusters: int,
        all_topics_needing_review: List[Topic],
    ) -> List[TopicCluster]:
        """
        Select lecture clusters containing never-reviewed topics.

        Args:
            never_reviewed_topics: Topics that have never been practiced
            max_clusters: Maximum number of clusters to select
            all_topics_needing_review: All topics needing review (to include in clusters)

        Returns:
            TopicClusters for lectures with never-reviewed topics
        """
        # Group never-reviewed topics by lecture
        never_reviewed_by_lecture = self._group_topics_by_lecture(never_reviewed_topics)

        # Sort lectures (deterministic order)
        sorted_lectures = sorted(
            never_reviewed_by_lecture.keys(),
            key=lambda x: never_reviewed_by_lecture[x][0].created_dt,
        )

        clusters = []
        for source_id in sorted_lectures[:max_clusters]:
            # For each selected lecture, include ALL topics from that lecture that need review
            # (not just the never-reviewed ones)
            lecture_topics = [
                topic
                for topic in all_topics_needing_review
                if topic.source_id == source_id
            ]
            if lecture_topics:
                cluster = TopicCluster(topics=lecture_topics)
                clusters.append(cluster)

        return clusters

    def _select_greedy_lectures(
        self,
        previously_reviewed_topics: List[Topic],
        graph: nx.DiGraph,
        remaining_capacity: int,
        all_topics_needing_review: List[Topic],
    ) -> List[TopicCluster]:
        """
        Select lecture clusters using aggregated greedy coverage scores.

        Args:
            previously_reviewed_topics: Topics that have been practiced before
            graph: NetworkX DiGraph with prerequisite relationships
            remaining_capacity: Number of additional clusters we can select
            all_topics_needing_review: All topics needing review (for coverage calculation)

        Returns:
            TopicClusters for highest-scoring lectures
        """
        # Calculate greedy coverage weights for all previously-reviewed topics
        coverage_sets = self.calculate_all_coverage_weights(
            previously_reviewed_topics, graph
        )

        # Group topics by lecture and aggregate their greedy scores
        lecture_groups = self._group_topics_by_lecture(previously_reviewed_topics)
        lecture_scores = {}

        for source_id, topics in lecture_groups.items():
            # Sum individual topic scores to get lecture score
            lecture_score = 0
            for topic in topics:
                topic_coverage = coverage_sets[topic.name]
                # Sum all coverage weights for this topic (total diagnostic value)
                topic_score = sum(topic_coverage.values())
                lecture_score += topic_score
            lecture_scores[source_id] = lecture_score

        # Sort lectures by aggregated score (highest first)
        sorted_lectures = sorted(
            lecture_scores.items(), key=lambda x: x[1], reverse=True
        )

        # Select top lectures up to remaining capacity
        clusters = []
        for source_id, score in sorted_lectures[:remaining_capacity]:
            # Include all topics from this lecture that need review
            lecture_topics = [
                topic
                for topic in all_topics_needing_review
                if topic.source_id == source_id
            ]

            if lecture_topics:  # Only create cluster if there are topics
                cluster = TopicCluster(topics=lecture_topics)
                clusters.append(cluster)

        return clusters
