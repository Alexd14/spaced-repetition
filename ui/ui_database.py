"""
UI-focused database interface for presentation queries.
Handles read-only queries optimized for UI display needs.
"""

from typing import Dict, List

from adaptive_learning.database import Database


class UIDatabase(Database):
    """UI-specific database interface for presentation queries."""

    def get_sources_with_topics(self) -> List[Dict]:
        """Get all sources with their topics, ordered by source add date (newest first)."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT s.name as source_name, s.file_path, s.added_at, t.name as topic_name
                FROM sources s 
                LEFT JOIN topics t ON s.source_id = t.source_id
                ORDER BY s.added_at DESC, t.name ASC
                """
            )

            # Group topics by source
            sources_dict = {}
            for row in cursor.fetchall():
                source_key = (row["source_name"], row["file_path"], row["added_at"])

                if source_key not in sources_dict:
                    sources_dict[source_key] = {
                        "name": row["source_name"],
                        "file_path": row["file_path"],
                        "added_at": row["added_at"],
                        "topics": [],
                    }

                # Only add topic if it exists (LEFT JOIN can return NULL)
                if row["topic_name"]:
                    sources_dict[source_key]["topics"].append(row["topic_name"])

            return list(sources_dict.values())
