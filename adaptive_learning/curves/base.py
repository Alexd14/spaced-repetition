from abc import ABC, abstractmethod
from datetime import datetime

from adaptive_learning.models import Topic


class BaseForgettingCurve(ABC):
    @abstractmethod
    def predict_recall(self, days_since_practice: float) -> float:
        ...

    @abstractmethod
    def update(self, days_since_practice: float, outcome: int) -> None:
        ...

    @classmethod
    @abstractmethod
    def from_topic(cls, topic) -> "BaseForgettingCurve":
        ...

    @classmethod
    @abstractmethod
    def predict_recall_for_topic(cls, topic) -> float:
        ...

    @classmethod
    @abstractmethod
    def update_from_event(cls, topic, event) -> Topic:
        ...

    @classmethod
    @abstractmethod
    def get_next_practice_time(cls, topic) -> datetime:
        ...
