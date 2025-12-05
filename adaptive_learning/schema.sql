-- Adaptive Learning System Database Schema
-- SQLite schema for topics, prerequisites, problems, and practice tracking

-- Sources table
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    name TEXT NOT NULL, -- User-defined name
    file_path TEXT NOT NULL UNIQUE,
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Topics table
CREATE TABLE IF NOT EXISTS topics (
    topic_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    source_id TEXT NOT NULL,
    created_dt TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    -- Keep curve state flexible as JSON
    curve_state TEXT DEFAULT '{}' CHECK (json_valid(curve_state)),
    FOREIGN KEY (source_id) REFERENCES sources(source_id)
);

-- Prerequisites table (many-to-many relationship)
CREATE TABLE IF NOT EXISTS prerequisites (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prerequisite_topic_id TEXT NOT NULL,
    dependent_topic_id TEXT NOT NULL,
    strength INTEGER NOT NULL,
    FOREIGN KEY (prerequisite_topic_id) REFERENCES topics(topic_id),
    FOREIGN KEY (dependent_topic_id) REFERENCES topics(topic_id),
    UNIQUE(prerequisite_topic_id, dependent_topic_id)
);

-- Problem sets table
CREATE TABLE IF NOT EXISTS problem_sets (
    problem_set_id TEXT PRIMARY KEY,
    created_dt TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Problems table
CREATE TABLE IF NOT EXISTS problems (
    problem_id TEXT PRIMARY KEY,
    problem_set_id TEXT NOT NULL,
    topic_name TEXT NOT NULL,
    question TEXT NOT NULL,
    solution TEXT NOT NULL,
    time_to_solve INTEGER NOT NULL,
    difficulty TEXT NOT NULL,
    topic_last_practiced_at TIMESTAMP NULL,
    FOREIGN KEY (problem_set_id) REFERENCES problem_sets(problem_set_id)
);

-- Problem-Topic junction table (many-to-many relationship)
CREATE TABLE IF NOT EXISTS problem_topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem_id TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    FOREIGN KEY (problem_id) REFERENCES problems(problem_id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES topics(topic_id),
    UNIQUE(problem_id, topic_id)
);

-- Practice results table (for tracking all answers)
CREATE TABLE IF NOT EXISTS practice_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem_id TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    outcome INTEGER NOT NULL, -- 0 or 1
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (problem_id) REFERENCES problems(problem_id),
    FOREIGN KEY (topic_id) REFERENCES topics(topic_id)
);

-- Indexes for better performance
CREATE INDEX IF NOT EXISTS idx_topics_source ON topics(source_id);
CREATE INDEX IF NOT EXISTS idx_problems_set ON problems(problem_set_id);
CREATE INDEX IF NOT EXISTS idx_problem_topics_problem ON problem_topics(problem_id);
CREATE INDEX IF NOT EXISTS idx_problem_topics_topic ON problem_topics(topic_id);
CREATE INDEX IF NOT EXISTS idx_practice_results_topic ON practice_results(topic_id);
CREATE INDEX IF NOT EXISTS idx_practice_results_timestamp ON practice_results(timestamp);