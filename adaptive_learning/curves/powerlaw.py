import math
from datetime import datetime, timedelta, timezone
from typing import Tuple

from adaptive_learning.curves.base import BaseForgettingCurve
from adaptive_learning.models import Topic
from adaptive_learning.services.update_strategies import UpdateEvent

THETA_K_MIN = -2.0
THETA_K_MAX = 3.7
BETA_MIN = 0.3
BETA_MAX = 2.0


class PowerLawCurve(BaseForgettingCurve):
    """
    Power law forgetting curve with log-scale parameterization: P(recall) = (1 + Δt / k)^-β

    Uses theta_k = log(k) for more stable gradient updates, based on the external implementation.
    """

    def __init__(
        self,
        initial_theta_k: float,  # log(k) - log time scale
        initial_beta: float,  # decay rate
        learning_rate_k: float,  # learning rate for θ_k
        learning_rate_beta: float,  # learning rate for β
    ):
        """
        Initialize the power law forgetting curve model.

        Args:
            initial_theta_k: Initial log time scale (θ_k = log(k))
            initial_beta: Initial decay rate (β > 0)
            learning_rate_k: Learning rate for θ_k updates
            learning_rate_beta: Learning rate for β updates
        """
        # Clip initial parameters to valid ranges
        self.theta_k = max(THETA_K_MIN, min(THETA_K_MAX, initial_theta_k))
        self.beta = max(BETA_MIN, min(BETA_MAX, initial_beta))
        self.learning_rate_k = learning_rate_k
        self.learning_rate_beta = learning_rate_beta

    def get_k(self) -> float:
        """Get the current time scale k = exp(θ_k)"""
        return math.exp(self.theta_k)

    def predict_recall(self, days_since_practice: float) -> float:
        """
        Predict probability of correct recall after given time.

        P = (1 + Δt / k)^-β = (1 + Δt / exp(θ_k))^-β
        """
        assert days_since_practice >= 0
        k = self.get_k()
        return (1 + days_since_practice / k) ** (-self.beta)

    def update(self, days_since_practice: float, outcome: int) -> None:
        """
        Mutate the curve based on a new observation.

        Will update the theta_k and beta parameters in place.
        """
        assert days_since_practice and days_since_practice >= 0

        prediction = self.predict_recall(days_since_practice)

        grad_theta_k, grad_beta = self.compute_gradients(
            days_since_practice, outcome, prediction
        )

        self.theta_k += self.learning_rate_k * grad_theta_k
        self.beta += self.learning_rate_beta * grad_beta

        self.theta_k = max(THETA_K_MIN, min(THETA_K_MAX, self.theta_k))
        self.beta = max(BETA_MIN, min(BETA_MAX, self.beta))

    def compute_gradients(
        self, days_since_practice: float, outcome: int, prediction: float
    ) -> Tuple[float, float]:
        """
        Compute gradients of log-likelihood with respect to θ_k and β.

        Returns:
            (gradient_theta_k, gradient_beta)
        """
        k = self.get_k()

        # Compute dP/dθ_k
        # P = (1 + Δt / exp(θ_k))^-β
        # dP/dθ_k = β × P × (Δt / exp(θ_k)) / (1 + Δt / exp(θ_k))
        denominator = 1 + days_since_practice / k
        dP_dtheta_k = self.beta * prediction * (days_since_practice / k) / denominator

        # Compute dP/dβ
        # P = (1 + Δt / k)^-β
        # dP/dβ = -log(1 + Δt / k) × P
        dP_dbeta = -math.log(denominator) * prediction

        # Compute gradients of log-likelihood
        surprise = outcome - prediction
        variance_term = max(
            prediction * (1 - prediction), 1e-10
        )  # Avoid division by zero

        gradient_theta_k = surprise * dP_dtheta_k / variance_term
        gradient_beta = surprise * dP_dbeta / variance_term

        return gradient_theta_k, gradient_beta

    @classmethod
    def from_topic(cls, topic) -> "PowerLawCurve":
        """Create a PowerLawCurve instance from a topic's curve state."""
        if not topic.curve_state:
            topic.curve_state = {
                "theta_k": -0.5,  # log(k=0.6)
                "beta": 0.7,
                "learning_rate_k": 0.2,
                "learning_rate_beta": 0.05,
                "last_practice_date_meta": None,
            }

        state = topic.curve_state

        curve = cls(
            initial_theta_k=state["theta_k"],
            initial_beta=state["beta"],
            learning_rate_k=state["learning_rate_k"],
            learning_rate_beta=state["learning_rate_beta"],
        )
        return curve

    @classmethod
    def predict_recall_for_topic(cls, topic: Topic) -> float:
        """
        Predict recall probability for a topic.
        """
        curve = cls.from_topic(topic)

        days_since = (
            datetime.now(timezone.utc) - topic.last_practice_time
        ).total_seconds() / (60 * 60 * 24)

        return curve.predict_recall(days_since)

    @classmethod
    def update_from_event(cls, topic, event: UpdateEvent) -> Topic:
        """
        Update a topic's forgetting curve based on an UpdateEvent.

        Returns:
            The updated topic with the new curve state.
        """
        curve = cls.from_topic(topic)

        # Scale learning rates for this update only
        original_lr_k = curve.learning_rate_k

        original_lr_beta = curve.learning_rate_beta
        curve.learning_rate_k *= event.learning_rate_damping
        curve.learning_rate_beta *= event.learning_rate_damping

        curve.update(event.days_since, event.outcome)

        topic.curve_state.update(
            {
                "theta_k": curve.theta_k,
                "beta": curve.beta,
                "learning_rate_k": original_lr_k,
                "learning_rate_beta": original_lr_beta,
                # dont use this date for predictions just for metadata
                "last_practice_date_meta": datetime.now(timezone.utc).isoformat(),
            }
        )

        return topic

    @classmethod
    def get_next_practice_time(
        cls, topic: Topic, practice_threshold: float
    ) -> datetime:
        """
        Calculate the next time the topic should be practised based on the power-law curve.

        Args:
            topic: Topic whose curve parameters are stored in ``topic.curve_state``.
            practice_threshold: Recall probability below which practice is due (0 < p < 1).

        Returns:
            UTC datetime when the predicted recall will fall to ``practice_threshold``.
            This can be a date in the past if the topic is overdue for practice.
        """
        if not (0.0 < practice_threshold < 1.0):
            raise ValueError("practice_threshold must be between 0 and 1.")

        curve = cls.from_topic(topic)
        k = curve.get_k()
        beta = curve.beta

        # Δt (in days) until recall probability decays to the threshold
        delta_days = k * (practice_threshold ** (-1 / beta) - 1)

        return topic.last_practice_time + timedelta(days=delta_days)
