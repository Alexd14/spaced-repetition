import os

import networkx as nx
from dspy import LM
from loguru import logger

from adaptive_learning.models import TopicProblemHistory
from adaptive_learning.services.dspy_models import (
    GeneratedProblem,
    ProblemGenerator,
    TopicExtraction,
    TopicPrerequisiteExtraction,
    dependency_updater,
    multi_topic_question_generator,
    multi_topic_question_planner,
    problem_generator,
    problem_parser,
    topic_parser,
)

# ---------------------------- HELPERS ----------------------------


def generate_mermaid_graph(graph: nx.DiGraph) -> str:
    """
    Generate a mermaid flowchart representation of the prerequisite graph.

    Args:
        graph: NetworkX DiGraph with prerequisite relationships

    Returns:
        Mermaid flowchart string showing the current graph structure
    """
    if not graph.nodes():
        return "graph TD\n    %% No topics in graph yet"

    lines = ["graph TD"]

    # Add nodes with descriptions
    for node in graph.nodes():
        # Clean node name for mermaid (replace spaces with underscores)
        clean_name = node.replace(" ", "_").replace("-", "_")
        lines.append(f'    {clean_name}["{node}"]')

    # Add edges with strength labels
    for source, target, data in graph.edges(data=True):
        clean_source = source.replace(" ", "_").replace("-", "_")
        clean_target = target.replace(" ", "_").replace("-", "_")
        strength = data.get("strength", 0)
        lines.append(f"    {clean_source} -->|{strength:.1f}| {clean_target}")

    return "\n".join(lines)


# ---------------------------- RUN ----------------------------


def extract_new_topics_from_content(
    content: str, current_topics: list[TopicExtraction]
) -> list[TopicExtraction]:
    lm = LM(
        model="openrouter/google/gemini-2.0-flash-001",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=10_000,
        temperature=0.0,
    )

    parsed_topics = topic_parser(
        lecture_content=content,
        current_topics=current_topics,
        lm=lm,
    )

    return parsed_topics.topics


def get_most_similar_name(name: str, names: list[str]) -> str:
    """
    Get the most similar name to the given name from the list of names.
    """
    import Levenshtein

    print("Checking for name:", name)
    print("Current topics:", names)

    return min(names, key=lambda x: Levenshtein.distance(name, x))


def get_new_prerequisite_relationships(
    existing_topics: list[TopicExtraction],
    new_topics: list[TopicExtraction],
    starting_graph: nx.DiGraph,
) -> list[TopicPrerequisiteExtraction]:
    current_graph_mermaid = generate_mermaid_graph(starting_graph)

    lm = LM(
        # model="openrouter/google/gemini-2.5-flash",
        model="openrouter/google/gemini-2.0-flash-001",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=10_000,
        temperature=0.0,
    )

    updated_prerequisites_raw = dependency_updater(
        current_graph=current_graph_mermaid,
        existing_topics=existing_topics,
        new_topics=new_topics,
        lm=lm,
    )

    existing_topic_names = [topic.name for topic in existing_topics]
    new_topic_names = [topic.name for topic in new_topics]

    # ensure the new refrenced prerequisite names exist
    new_prerequisites = []
    for prerequisite in updated_prerequisites_raw.new_prerequisites:
        if prerequisite.prerequisite not in (
            all_topic_names := [*existing_topic_names, *new_topic_names]
        ):
            logger.warning(
                f"New topic '{prerequisite.topic}' is refrencing prerequisite '{prerequisite.prerequisite}' but prerequisite not found in existing_topics or new_topics. Not adding to graph."
            )
            print(get_most_similar_name(prerequisite.prerequisite, all_topic_names))
            continue
        if prerequisite.topic not in new_topic_names:
            logger.warning(
                f"New topic '{prerequisite.topic}' is refrencing prerequisite '{prerequisite.prerequisite}' but the NEW topic '{prerequisite.topic}' not found in new_topics. Not adding to graph."
            )
            print(get_most_similar_name(prerequisite.topic, new_topic_names))
            continue
        else:
            new_prerequisites.append(prerequisite)

    return new_prerequisites


def generate_problems_for_topic(
    topic: TopicExtraction, number_of_problems: int, topic_history: list
) -> list[ProblemGenerator]:
    lm = LM(
        # model="openrouter/openai/gpt-5-mini",
        model="openrouter/google/gemini-2.5-flash",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=30_000,
    )

    problems = []
    # Extract questions from topic history for current session tracking
    past_questions = [
        history.format_for_llm()
        for history in sorted(topic_history, key=lambda x: x.result.timestamp)
    ]

    for _ in range(number_of_problems):
        logger.debug(f"Generating problem for topic: {topic.name}")
        problem = problem_generator(
            topic_name=topic.name,
            topic_description=topic.description,
            past_questions=past_questions,
            lm=lm,
        )
        problems.append(problem)
        # Add the newly generated question to the list for the next iteration
        past_questions.append(problem.question)

    return problems


def generate_multi_topic_problems(
    topics_needing_review: list[TopicExtraction],
    past_questions: list[TopicProblemHistory],
) -> list[GeneratedProblem]:
    """
    Generate multi-topic problems using two-stage LLM approach.

    Stage 1: Planning - Analyze lecture content and create natural language strategy
    Stage 2: Generation - Generate all questions in a single call based on the strategy

    Args:
        lecture_content: Full content of the lecture
        topics_needing_review: Topics from this lecture that need review
        problems_per_combination: Target number of questions to generate

    Returns:
        List of generated multi-topic problems
    """
    large_lm = LM(
        model="openrouter/google/gemini-2.5-pro",
        # model="openrouter/openai/gpt-5-mini",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=30_000,
    )

    small_lm = LM(
        model="openrouter/google/gemini-2.5-flash",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=10_000,
        temperature=0.0,
    )

    logger.debug(
        f"Planning multi-topic questions for {len(topics_needing_review)} topics"
    )

    # Stage 1: Planning - Create strategic question plan

    past_questions = [
        history.format_for_llm()
        for history in sorted(past_questions, key=lambda x: x.result.timestamp)
    ]

    planning_result = multi_topic_question_planner(
        topics_needing_review=topics_needing_review,
        past_questions=past_questions,
        lm=large_lm,
    )
    print("-------------------------------- PLANNER --------------------------------")
    print(planning_result.question_strategy)

    logger.debug("Generated question strategy")

    # Stage 2: Generation - Generate all questions in single call
    generation_result = multi_topic_question_generator(
        question_strategy=planning_result.question_strategy,
        lm=small_lm,
    )
    print("-------------------------------- GENERATOR --------------------------------")
    print(generation_result.problems)
    # print(generation_result)

    # parser_lm = LM(
    #     model="openrouter/google/gemini-2.5-flash",
    #     base_url="https://openrouter.ai/api/v1",
    #     api_key=os.getenv("OPENROUTER_API_KEY"),
    #     max_tokens=30_000,
    # )

    formatted_problems = problem_parser(
        freeform_problem=generation_result.problems,
        lm=small_lm,
    )
    print("-------------------------------- PARSER --------------------------------")
    print(formatted_problems.parsed_problems)

    print(problem_parser.inspect_history())

    logger.debug(
        f"Generated {len(formatted_problems.parsed_problems)} multi-topic problems"
    )
    return formatted_problems.parsed_problems
