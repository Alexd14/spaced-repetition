from datetime import datetime, timezone
from typing import List, Tuple

import nanoid
import networkx as nx

from adaptive_learning.models import Prerequisite, Source, Topic
from adaptive_learning.services.llm import (
    extract_new_topics_from_content,
    get_new_prerequisite_relationships,
)


class TopicExtractionService:
    def __init__(self):
        pass

    def get_new_topics_and_prerequisites_from_file(
        self,
        file_path: str,
        starting_topics: List[Topic],
        source_name: str,
        starting_graph: nx.DiGraph,
    ) -> Tuple[List[Topic], List[Prerequisite], Source]:
        """
        Extract new topics and prerequisites from a file.

        Extraction logic is like 5 lines of code.
        Most of the code in here is type conversion from the LLM's output to our models.

        Args:
            file_path: The path to the file to extract topics and prerequisites from.
            starting_topics: The current topics to use as a reference for extracting new topics and prerequisites.
            source_name: User-defined name for the source (defaults to filename if not provided).

        Returns:
            Tuple of (new_topics, new_prerequisites, source)
        """
        with open(file_path, "r") as f:
            content = f.read()

        starting_topics_extraction = [
            topic.to_extraction() for topic in starting_topics
        ]
        new_topics_extraction = extract_new_topics_from_content(
            content=content,
            current_topics=starting_topics_extraction,
        )

        source_id = nanoid.generate(size=6)
        source = Source(
            source_id=source_id,
            name=source_name,
            file_path=file_path,
            added_at=datetime.now(timezone.utc),
        )

        creation_time = datetime.now(timezone.utc)
        new_topics = [
            Topic(
                topic_id=nanoid.generate(size=5),
                name=topic.name,
                description=topic.description,
                source_id=source_id,
                created_dt=creation_time,
                last_practice_time=creation_time,
            )
            for topic in new_topics_extraction
        ]

        if len(starting_topics) > 0:
            new_prerequisites_extraction = get_new_prerequisite_relationships(
                starting_graph=starting_graph,
                new_topics=new_topics_extraction,
                existing_topics=starting_topics_extraction,
            )
        else:
            new_prerequisites_extraction = []

        all_topics = [
            *starting_topics,
            *new_topics,
        ]  # there can be inter lecture dependencies

        new_prerequisites = [
            Prerequisite(
                dependent=next(
                    topic for topic in new_topics if topic.name == prerequisite.topic
                ),
                prerequisite=next(
                    topic
                    for topic in all_topics
                    if topic.name == prerequisite.prerequisite
                ),
                strength=prerequisite.strength,
            )
            for prerequisite in new_prerequisites_extraction
        ]

        return new_topics, new_prerequisites, source

    def build_prerequisite_graph(
        self, topics: List[Topic], prerequisites: List[Prerequisite]
    ) -> nx.DiGraph:
        """
        Build a prerequisite DAG from prerequisites to dependent topics with transitive reduction.

        Each topic is represented as a node in the graph.
        Edges point from a prerequisite to a dependent topic.

        The edge strength range from 0 to 1 and indicates how much knowing the dependent topic implies of knowing the prerequisite (this is important to internalize).
        For example, if I can answer a question about a dependent topic and the edge strength is 1, it implies full knowledge of the prerequisite.
        """

        # add a node for each topic
        G = nx.DiGraph()
        for topic in topics:
            G.add_node(topic.name, original_object=topic)

        # add an edge for each prerequisite
        for prerequisite in prerequisites:
            G.add_edge(
                prerequisite.prerequisite.name,
                prerequisite.dependent.name,
                strength=prerequisite.strength / 10,  # normalize to 0-1
                original_object=prerequisite,
            )
        return self._reduce_transitive_edges(G)

    def _reduce_transitive_edges(self, graph: nx.DiGraph) -> nx.DiGraph:
        """
        Remove transitive edges from the prerequisite graph.

        This removes redundant edges where a path exists through intermediate nodes.
        For example, if A->B->C exists and A->C also exists, A->C will be removed.

        Args:
            graph: The original prerequisite graph

        Returns:
            A new graph with transitive edges removed
        """
        tr_graph = nx.transitive_reduction(graph.copy())

        final_graph = nx.DiGraph()

        for node, data in graph.nodes(data=True):
            final_graph.add_node(node, **data)

        for edge in tr_graph.edges():
            source, target = edge
            edge_data = graph.edges[source, target]
            final_graph.add_edge(source, target, **edge_data)

        return final_graph


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    # python -m adaptive_learning.services.topic_extraction
    mds = [
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/0903b4b404284cd14b66ecccea103fd4_MIT18_06SCF11_Ses1.2sum/0903b4b404284cd14b66ecccea103fd4_MIT18_06SCF11_Ses1.2sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/1963da71c4d96e5d14e7939780f79bcc_MIT18_06SCF11_Ses1.3sum/1963da71c4d96e5d14e7939780f79bcc_MIT18_06SCF11_Ses1.3sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/c5961452fbb31f8a0b34ecd0ffc5cdc4_MIT18_06SCF11_Ses1.4sum/c5961452fbb31f8a0b34ecd0ffc5cdc4_MIT18_06SCF11_Ses1.4sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/33b21afab62ea8df6c7bd241240df60d_MIT18_06SCF11_Ses1.5sum/33b21afab62ea8df6c7bd241240df60d_MIT18_06SCF11_Ses1.5sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/a9361fe289da445a7ca1fe2f88b55ca7_MIT18_06SCF11_Ses1.6sum/a9361fe289da445a7ca1fe2f88b55ca7_MIT18_06SCF11_Ses1.6sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/dddb31dfe72d2e2e2fd09e74713b7775_MIT18_06SCF11_Ses1.7sum/dddb31dfe72d2e2e2fd09e74713b7775_MIT18_06SCF11_Ses1.7sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/f5a74578196a8afc2fd2ba8581acb17f_MIT18_06SCF11_Ses1.8sum/f5a74578196a8afc2fd2ba8581acb17f_MIT18_06SCF11_Ses1.8sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/0bbc30e3f1d7933ea07a2d2e9ab050d9_MIT18_06SCF11_Ses1.9sum/0bbc30e3f1d7933ea07a2d2e9ab050d9_MIT18_06SCF11_Ses1.9sum.md",
        "/Users/alex/Documents/research/learning_curve/scratch/lecture_content_md/62a9db9eeab190694d40afe4734068ca_MIT18_06SCF11_Ses1.10sum/62a9db9eeab190694d40afe4734068ca_MIT18_06SCF11_Ses1.10sum.md",
    ]
    service = TopicExtractionService()
    topics = []
    prerequisites = []
    for md in mds:
        (
            topics_new,
            prerequisites_new,
        ) = service.get_new_topics_and_prerequisites_from_file(md, topics)
        topics.extend(topics_new)
        prerequisites.extend(prerequisites_new)

    G = service.build_prerequisite_graph(topics, prerequisites)
    print(f"Original graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Write original graph (with metadata)
    nx.drawing.nx_pydot.write_dot(G, "graph_original_with_metadata.dot")

    # Write original graph without metadata
    G_original_clean = nx.DiGraph()
    for node in G.nodes():
        G_original_clean.add_node(node)
    for source, target, data in G.edges(data=True):
        G_original_clean.add_edge(source, target, strength=data.get("strength", 0))
    nx.drawing.nx_pydot.write_dot(G_original_clean, "graph_original.dot")

    # Apply transitive reduction
    G_reduced = service.reduce_transitive_edges(G)
    print(
        f"Reduced graph: {G_reduced.number_of_nodes()} nodes, {G_reduced.number_of_edges()} edges"
    )

    # Print the reduced graph as a dot file (without metadata)
    G_reduced_clean = nx.DiGraph()

    # Add nodes without metadata
    for node in G_reduced.nodes():
        G_reduced_clean.add_node(node)

    # Add edges with only strength attribute (normalized)
    for source, target, data in G_reduced.edges(data=True):
        G_reduced_clean.add_edge(source, target, strength=data.get("strength", 0))

    nx.drawing.nx_pydot.write_dot(G_reduced_clean, "graph_reduced.dot")
