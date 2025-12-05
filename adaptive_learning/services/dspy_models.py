import networkx as nx
from dspy import ChainOfThought, InputField, OutputField, Predict, Signature
from pydantic import BaseModel, Field

# ---------------------------- MODEL DEFINITIONS ----------------------------


class TopicExtraction(BaseModel):
    name: str = Field(description="Name of the topic")
    description: str = Field(
        description="A substantial description of the topic along with what was taught in the lecture"
    )


class LectureTopicsExtraction(BaseModel):
    lecture_number: int
    topics: list[TopicExtraction]


class TopicPrerequisiteExtraction(BaseModel):
    topic: str = Field(
        description="Exact name of the topic dependent on the prerequisite"
    )
    prerequisite: str = Field(description="Exact name of the prerequisite topic")
    explanation: str = Field(
        description="Brief explanation of why this is a prerequisite"
    )
    strength: int = Field(description="Range 0-10")


# ---------------------------- DSPY SIGNATURES ----------------------------


class ParseTopics(Signature):
    """
    Extract complete procedural skills from college-level educational content that can be used to create tests for students' procedural knowledge.

    Focus on unified skills that combine related steps, not isolated definitions. Each skill should be substantial enough to generate multiple test problems.

    Combine related concepts into complete procedures (e.g., "Gaussian elimination and back substitution" rather than separate "pivots", "elimination", "back substitution").

    If a topic already exists in the current_topics list, do not extract it again.
    """

    lecture_content: str = InputField(description="The content of the lecture")
    current_topics: list[TopicExtraction] = InputField(
        description="The topics that have already been extracted from past lectures"
    )
    lecture_summary: str = OutputField(description="A summary of the lecture")
    topics: list[TopicExtraction] = OutputField(
        description="The concepts that have been extracted from the lecture, that are not in the current_concepts list"
    )


# class UpdatePrerequisiteGraph(Signature):
#     """
#     Identify prerequisite relationships between the given NEW topics and the given EXISTING topics.

#     For each NEW topic, determine which EXISTING topics are prerequisites and rate the strength of dependency from 0-10:
#     - 10: Must completely master prerequisite topic (if student can solve advanced problems, they definitely know prerequisite) OR topics are essentially the same
#     - 7-9: Must understand most concepts from the prerequisite topic
#     - 4-6: Need moderate understanding of prerequisite concepts
#     - 1-3: Only basic familiarity with prerequisite needed
#     - 0: No meaningful prerequisite dependency

#     Focus on genuine learning dependencies where mastering the prerequisite is necessary for success with the new topic.
#     """

#     new_topics: list[TopicExtraction] = InputField(
#         description="List of new topics extracted from the current lecture"
#     )

#     existing_topics: list[str] = InputField(
#         description="List of topic names that have been processed in previous lectures"
#     )


#     new_prerequisites: list[TopicPrerequisiteExtraction] = OutputField(
#         description="List of prerequisite relationships where existing topics are prerequisites for new topics"
#     )


class UpdatePrerequisiteGraphWithContext(Signature):
    """
    Given the current prerequisite tree and new topics, identify the new prerequisite relationships
    that should be added to the tree.

    The current tree shows existing topics and their relationships. You should:
    1. Analyze each new topic and identify its prerequisites, considering both dependencies on existing topics and dependencies on other new topics being added.
    2. Consider the existing tree structure to avoid creating redundant relationships.
       - Only add direct prerequisite relationships (avoid transitive edges).
    3. Rate dependency strength from 0-10 where:
       - 10: Must completely master prerequisite (solving advanced problems proves prerequisite knowledge)
       - 7-9: Must understand most concepts from prerequisite
       - 4-6: Need moderate understanding of prerequisite
       - 1-3: Only basic familiarity needed
       - 0: No meaningful dependency

    IMPORTANT: Avoid creating transitive edges. If topic A already connects to C through B (A->B->...->C->D),
    do NOT add a direct A->D edge.
    """

    existing_topics: list[TopicExtraction] = InputField(
        description="List of existing topics with their descriptions for context"
    )

    current_graph: str = InputField(
        description="Mermaid flowchart showing the current prerequisite graph structure"
    )

    new_topics: list[TopicExtraction] = InputField(
        description="List of new topics extracted from the current lecture"
    )

    new_prerequisites: list[TopicPrerequisiteExtraction] = OutputField(
        description="List of NEW prerequisite relationships to add. Remeber to avoid creating transitive edges."
    )


"""
Create a targeted practice problem that reinforces conceptual understanding and promotes
long-term retention for the specified topic.

Design a problem that emphasizes critical thinking and the application of mathematical concepts.
The problem should incorporate challenges that boost memory consolidation through effortful learning.

The problem you create will be part of a spaced repetition practice set covering multiple mathematical
topics to optimize long-term retention of course material.

Ensure there is enough variation in the problems to prevent pattern recognition and maintain cognitive
engagement throughout the practice. If a list of existing problems for this topic is provided, make
sure the new problem is distinct by altering mathematical contexts, solution methods, complexity, and
problem formulations. Also, consider problems that are more conceptual and less procedural when
procedural problems are already present. This will support robust knowledge transfer when the problem
is featured alongside diverse problem types in the practice set.
"""


# class ProblemGenerator(Signature):
#     """
#     Create a targeted textbook like practice problem that tests a students
#     understanding and promotes long-term retention for the specified topic.

#     Design a problem that emphasizes critical thinking and tests the application of
#     mathematical concepts along with the students mental model of the concept. The
#     problem should incorporate challenges that boost memory consolidation through
#     effortful learning.

#     If a list of existing problems for this topic is provided, make sure the new
#     problem is distinct by altering mathematical contexts, solution methods,
#     complexity, and problem formulations. For every procedural problem, create
#     another challenging conceptual problem that tests the students understanding
#     of the concept that tests if the student really understands the topic and not just the procedure.
#     Ensure there is enough variation in the problems to prevent pattern recognition.
#     """

#     topic_name: str = InputField(description="Name of the mathematical topic")
#     topic_description: str = InputField(
#         description="Description of the mathematical topic"
#     )
#     past_questions: list[str] = InputField(
#         description="Problems that have already been generated for this topic"
#     )


#     question: str = OutputField(description="The problem question in markdown format")
#     solution: str = OutputField(description="Step-by-step solution in markdown format")
#     time_to_solve: int = OutputField(
#         description="The time it takes to solve the problem in minutes"
#     )
#     difficulty: str = OutputField(description="easy, medium, or hard")
class ProblemGenerator(Signature):
    """
    Generate a textbook-style practice problem that targets deep understanding, critical thinking,
    and long-term retention for the specified mathematical topic.

    Each problem should require active application of concepts rather than rote memorization or
    pattern recognition. Problems must encourage effortful retrieval and multi-step reasoning to
    help students consolidate their mental models. Emphasize situations where students must connect
    ideas, justify choices, or reflect on the meaning of mathematical operations.

    When applicable, accompany each procedural problem with a paired conceptual problem. The
    conceptual variant should challenge the student's understanding of *why* the procedure works
    or when it is valid, ensuring the student grasps both execution and meaning.

    If prior problems are provided, ensure the new one is clearly distinct by varying the
    mathematical context, question structure, required method, or degree of abstraction. Avoid
    superficial rewordings. Create diversity in both form and cognitive demand to reduce
    overfitting to known patterns and improve transferability.

    Problems should be clearly stated and appropriately scoped for students to attempt
    independently. Complexity should come from the thinking required—not from confusing phrasing
    or extraneous information.
    """

    topic_name: str = InputField(description="Name of the mathematical topic")
    topic_description: str = InputField(
        description="Description of the mathematical topic"
    )
    past_questions: list[str] = InputField(
        description="Problems that have already been generated for this topic"
    )

    question: str = OutputField(description="The problem question in markdown format")
    solution: str = OutputField(description="Step-by-step solution in markdown format")
    time_to_solve: int = OutputField(
        description="The time it takes to solve the problem in minutes"
    )
    difficulty: str = OutputField(description="easy, medium, or hard")


class GeneratedProblem(BaseModel):
    question: str = Field(
        description="include the full problem prompt text in mathjax, including all part labels and sub-prompts, but exclude the solution text."
    )
    solution: str = Field(
        description="include the complete step-by-step solutions for all parts in order. Preserve all mathjax and formatting."
    )
    time_to_solve: int = Field(
        description="if per-part times are present, sum them; otherwise omit guessing and set to 30."
    )
    difficulty: str = Field(
        description='choose the hardest difficulty tag present among the parts using the order easy < medium < hard; if not specified, set to "medium".'
    )


class MultiTopicQuestionPlanner(Signature):
    """
    Plan a set of practice activities that maximize conceptual depth, retention, and useful variation
    across the provided topics. Target 15-45 minutes total, but prefer quality of reasoning over a time constraint.
    Prefer a small number of coherent multi-part problems that integrate multiple topics, with purposeful
    revisits across parts. Feel free to have multiple problems that cover different topics if it makes sense but do not
    default to one problem per topic unless that is the best way to design a problem. Tend to have a rough
    maxium of 3 topics per problem, anything more than that should be split into multiple problems.

    Decide the number of activities and the number of parts per activity. Select an anchor context and a sequence
    so earlier parts produce results or intuition that later parts reuse. Specify a mix of prompt types
    (compute, explain, predict, justify, compare), and include quick self-checks or invariant checks that connect
    topics (for example trace–determinant checks for eigenvalue work, or rank–orthogonality checks for projections).
    Vary contexts, representations, and solution paths so difficulty comes from thinking, not from wording.

    For each planned part, describe: the objective, question type, inputs to provide, expected answer form,
    a targeted misconception, and a quick verification or alternate route. Include estimated minutes per part and a
    total time target. Ensure at least two of the following conceptual moves appear in each activity:
    diagnose-and-repair, small perturbation and prediction, method choice with justification, constructive design
    (build an object with given spectral or geometric constraints), geometric interpretation. Conclude with a brief
    reflection or transfer part that synthesizes the topics.

    Output a clear natural-language plan another model can follow directly, seperate each activity by a horizontal rule
    and problem #, plus a minimal outline of the final part using labels (a), (b), (c) with one-line prompts to guide generation.
    """

    topics_needing_review: list[TopicExtraction] = InputField(
        description="Specific topics from this lecture that need review"
    )

    past_questions: list[str] = InputField(
        description="Previous questions that have been asked for these topics and the students outcome"
    )

    question_strategy: str = OutputField(
        description=(
            "Natural-language strategic plan for creating multi-topic questions, including the part-by-part outline."
        )
    )


class MultiTopicProblemGenerator(Signature):
    """
    Generate textbook-quality multi-part problems by following the provided planning strategy.

    Use minimal textbook format: each new problem should be delimited by a horizontal rule;
    no titles or intros; if needed include a one-line setup, then parts labeled
    (a), (b), (c), ... Each problem should integrate multiple topics and make parts relate.

    For each part, write a clear prompt in MathJax and a concise step-by-step solution that may
    reference earlier parts. Add a brief self-check, an estimated time for that part, and a difficulty
    tag (easy, medium, hard). End the problem with a short reflection or transfer part.

    Keep language precise and concise so the difficulty is in the reasoning. Output two blocks per
    problem: a single "question" block with all parts, and a matching "solution" block with all parts.
    After the solutions, state the total estimated time (sum of parts) and overall difficulty
    (hardest part).
    """

    question_strategy: str = InputField(
        description="Strategic plan for creating multi topic questions"
    )
    problems: str = OutputField(
        description="Generated multi topic problems in markdown format"
    )


class ProblemParser(Signature):
    """
    Parse the freeform markdown into a list of objects by grouping
    content under top-level problem header in textbook format.

    Grouping rule:
      - Start a new object only when encountering a top-level heading or clearly delineated marker
        that indicates the beginning of a distinct problem, multi part problems should be grouped together.
        Examples include markdown headings (e.g., "###" or "##"), titles (e.g., "Problem"), or other unambiguous
        structural cues that signify a new problem statement.
      - Do not split on "Part (a)/(b)/(c)". All parts of a problem stay in the same object.
      - If there is a global reflection that is not clearly under an existing problem,
        treat it as its own single problem.

    Textbook formatting (apply these edits while preserving math):
      - Remove problem titles and intro blurbs. Drop lines like "### Problem 1: ..." and any
        following narrative description that is not part of a specific part.
      - Replace part headings like "#### Part (a): <title>" with just "(a)" and move the actual
        prompt text that follows onto the same line as "(a)".
      - Remove "Question:" prefixes. Keep the prompt text only.
      - Build the `question` field as:
            <optional core setup, if any>
            (a) <prompt>
            (b) <prompt>
            ...
      - Build the `solution` field as:
            Solution.
            (a) <solution text>
            (b) <solution text>
            ...

    Metadata handling:
      - `time_to_solve`: sum any per-part times you find. If none are present, set 30.
      - `difficulty`: choose the hardest tag that appears across the parts
        using the order easy < medium < hard. If none appear, set "medium".
      - Keep any self-checks with the part solutions where they appear.

    Do not invent, omit, or reword content. Only structure, label, and properly format
    the existing text and MathJax equations so it renders correctly and reads like a
    clean textbook problem with parts (a), (b), (c), etc.
    """

    freeform_problem: str = InputField(
        description="Generated multi topic problems in markdown format"
    )
    parsed_problems: list[GeneratedProblem] = OutputField(
        description="List of structured problems"
    )


# ---------------------------- DSPY PREDICTORS ----------------------------

topic_parser = ChainOfThought(ParseTopics)
dependency_updater = ChainOfThought(UpdatePrerequisiteGraphWithContext)
problem_generator = ChainOfThought(ProblemGenerator)
multi_topic_question_planner = Predict(MultiTopicQuestionPlanner)
multi_topic_question_generator = Predict(MultiTopicProblemGenerator)
problem_parser = Predict(ProblemParser)
