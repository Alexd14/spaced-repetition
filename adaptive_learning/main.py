from typing import List

import networkx as nx
from loguru import logger

from adaptive_learning.curves.powerlaw import PowerLawCurve
from adaptive_learning.database import Database
from adaptive_learning.models import Prerequisite, ProblemSet, TopicCluster, Topic
from adaptive_learning.services.forgetting_curve import (
    ForgettingCurveService,
)
from adaptive_learning.services.optimal_topics import (
    LectureBasedTopicSelectionService,
    GreedyCoverageTopicService,
)
from adaptive_learning.services.problem_set import ProblemSetService
from adaptive_learning.services.topic_extraction import TopicExtractionService
from adaptive_learning.services.update_strategies import MultiHopPropagationStrategy


class AdaptiveLearningSystem:
    def __init__(self, db: Database, recall_threshold: float = 0.35):
        self.db = db
        self.recall_threshold = recall_threshold

        self._graph = None

        self.topic_service = TopicExtractionService()
        self.problem_set_service = ProblemSetService()

        self.curve_service = ForgettingCurveService(
            MultiHopPropagationStrategy(max_hops=4, damping_factor=0.8),
            PowerLawCurve,
        )

        # self.topic_picker = GreedyCoverageTopicService(
        #     max_topics=4, max_hops=4, basic_topics_first=False
        # )

        self.topic_picker = LectureBasedTopicSelectionService(
            max_topic_clusters=1, max_hops=4, basic_topics_first=True
        )

    @property
    def topics(self) -> List[Topic]:
        return self.db.load_topics()

    @property
    def prerequisites(self) -> List[Prerequisite]:
        return self.db.load_prerequisites()

    @property
    def graph(self) -> nx.DiGraph:
        if not self.topics:
            logger.warning(
                "Tried to build graph before topics are loaded. Returning empty graph."
            )
            return nx.DiGraph()
        if not self._graph:
            self._graph = self.topic_service.build_prerequisite_graph(
                self.topics, self.prerequisites
            )
        return self._graph

    def add_content(self, file_path: str, source_name: str) -> None:
        (
            topics_new,
            prerequisites_new,
            source,
        ) = self.topic_service.get_new_topics_and_prerequisites_from_file(
            file_path, self.topics, source_name, self.graph
        )

        # Save source first, then topics and prerequisites
        self.db.save_source(source)
        self.db.save_topics(topics_new)
        self.db.save_prerequisites(prerequisites_new)
        self._graph = None

    def get_topics_to_review(self) -> List[TopicCluster]:
        topics_needing_review = [
            topic
            for topic in self.topics
            if self.curve_service.predict_recall_for_topic(topic)
            < self.recall_threshold
        ]

        optimal_clusters = self.topic_picker.get_optimal_topics_for_review(
            self.graph, topics_needing_review
        )

        return optimal_clusters

    def get_daily_practice(self) -> ProblemSet:
        """Generate a problem set for topics that need review."""
        if outstanding_problem_set := self.db.outstanding_problem_set():
            return outstanding_problem_set

        topic_clusters = self.get_topics_to_review()

        if not topic_clusters:
            return ProblemSet.empty()

        # Collect historical questions for all topics in clusters
        topic_histories = {}
        for cluster in topic_clusters:
            for topic in cluster.topics:
                topic_histories[topic.topic_id] = self.db.get_questions_for_topic(
                    topic.topic_id
                )

        problem_set = self.problem_set_service.generate_problem_set(
            topic_clusters, problems_per_topic=1, topic_histories=topic_histories
        )

        self.db.save_problem_set(problem_set)

        return problem_set

    def answer_question(self, problem_id: str, correct: bool) -> None:
        """Process an answer to a question and update forgetting curves."""
        problem = self.db.get_problem_by_id(problem_id)

        if not problem:
            raise ValueError(f"Question {problem_id} not found")

        outcome = 1 if correct else 0

        updated_topics = self.curve_service.update_after_practice(
            problem.topic_ids, outcome, self.graph, self.topics
        )

        for topic_id in problem.topic_ids:
            self.db.save_practice_result(problem.problem_id, topic_id, outcome)

        self.db.update_topic_curve_state(updated_topics)
        self.db.update_problem(problem)
        self._graph = None
