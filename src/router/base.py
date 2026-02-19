from abc import ABC, abstractmethod
from typing import Literal

class BaseRouter(ABC):
    """
    Abstract base class for routing logic.
    """
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @abstractmethod
    def route(self, query: str) -> Literal["small", "large"]:
        """
        Decides whether to route the query to the 'small' or 'large' model.
        """
        if len(query) > 100:
            return "large"
        return "small"
