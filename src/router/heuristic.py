from src.router.base import BaseRouter
from typing import Literal

class HeuristicRouter(BaseRouter):
    """
    Routes queries based on a simple heuristic (e.g., length).
    """
    def __init__(self, threshold: int = 20):
        super().__init__()
        self.threshold = threshold

    def route(self, query: str) -> Literal["small", "large"]:
        """
        If query length > threshold, route to large model.
        Otherwise, route to small model.
        """
        word_count = len(query.split())
        if word_count > self.threshold:
            return "large"
        else:
            return "small"
