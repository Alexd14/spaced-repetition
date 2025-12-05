from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List

from nanoid import generate

from adaptive_learning.models import (
    Problem,
    ProblemSet,
    Topic,
    TopicCluster,
    TopicProblemHistory,
)
from adaptive_learning.services.llm import (
    generate_multi_topic_problems,
    generate_problems_for_topic,
)


class ProblemSetService:
    def __init__(self):
        pass

    def generate_problem_set(
        self,
        topic_clusters: List[TopicCluster],
        topic_histories: Dict[str, List[TopicProblemHistory]],
        problems_per_topic: int = 5,
        max_workers: int = 5,
    ) -> ProblemSet:
        """
        Generate a problem set for the given topic clusters.
        """

        for i, topic_cluster in enumerate(topic_clusters):
            print(f"topic_cluster {i}")
            for topic in topic_cluster.topics:
                print("topic.name: ", topic.name)

        all_problems = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_cluster = {
                executor.submit(
                    self.generate_problems_for_topic_cluster,
                    topic_cluster,
                    problems_per_topic,
                    topic_histories,
                ): topic_cluster
                for topic_cluster in topic_clusters
            }

            for future in as_completed(future_to_cluster):
                cluster_problems = future.result()
                all_problems.extend(cluster_problems)

        problem_set = ProblemSet(
            problem_set_id=generate(size=6),
            problems=all_problems,
            results=[],
            created_dt=datetime.now(timezone.utc),
        )

        return problem_set

    @staticmethod
    def generate_problems_for_topic_cluster(
        topic_cluster: TopicCluster,
        problems_per_topic: int,
        topic_histories: Dict[str, List[TopicProblemHistory]],
    ) -> List[Problem]:
        """Generate problems for a TopicCluster with branching logic."""
        if topic_cluster.is_multi_topic:
            return ProblemSetService.generate_problems_for_multi_topic(
                topic_cluster, problems_per_topic, topic_histories
            )
        else:
            topic = topic_cluster.topics[0]
            return ProblemSetService.generate_problems_for_single_topic(
                topic, problems_per_topic, topic_histories
            )

    @staticmethod
    def generate_problems_for_single_topic(
        topic: Topic,
        problems_per_topic: int,
        topic_histories: Dict[str, List[TopicProblemHistory]],
    ) -> List[Problem]:
        """Generate problems for a single topic and convert to Problem objects."""
        topic_history = topic_histories.get(topic.topic_id, [])
        generated_problems = generate_problems_for_topic(
            topic.to_extraction(), problems_per_topic, topic_history
        )

        topic_problems = []
        for generated_problem in generated_problems:
            problem = Problem(
                problem_id=generate(size=6),
                topic_ids=topic.topic_id,
                topic_name=topic.name,
                question=generated_problem.question,
                solution=generated_problem.solution,
                time_to_solve=generated_problem.time_to_solve,
                difficulty=generated_problem.difficulty,
                topic_last_practiced_at=topic.last_practice_time,
            )
            topic_problems.append(problem)
        return topic_problems

    @staticmethod
    def generate_problems_for_multi_topic(
        topic_cluster: TopicCluster,
        problems_per_topic: int,
        topic_histories: Dict[str, List[TopicProblemHistory]],
    ) -> List[Problem]:
        """Generate problems for a multi-topic cluster using integrated topic approach."""
        topics_for_llm = [topic.to_extraction() for topic in topic_cluster.topics]

        # Collect historical questions from all topics in cluster
        all_historical_questions = []
        for topic in topic_cluster.topics:
            topic_history = topic_histories.get(topic.topic_id, [])
            for history in topic_history:
                all_historical_questions.append(history)

        generated_problems = generate_multi_topic_problems(
            topics_needing_review=topics_for_llm,
            past_questions=all_historical_questions,
        )

        cluster_problems = []
        for generated_problem in generated_problems:
            topic_ids = [topic.topic_id for topic in topic_cluster.topics]
            topic_names = [topic.name for topic in topic_cluster.topics]

            most_recent_practice = max(
                topic.last_practice_time for topic in topic_cluster.topics
            )

            problem = Problem(
                problem_id=generate(size=6),
                topic_ids=topic_ids,
                topic_name=", ".join(topic_names),
                question=generated_problem.question,
                solution=generated_problem.solution,
                time_to_solve=generated_problem.time_to_solve,
                difficulty=generated_problem.difficulty,
                topic_last_practiced_at=most_recent_practice,
            )
            cluster_problems.append(problem)

        return cluster_problems
