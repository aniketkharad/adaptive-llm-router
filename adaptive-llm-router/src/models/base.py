from abc import ABC, abstractmethod
from typing import List, Dict, Any, Union

class BaseLLM(ABC):
    """
    Abstract base class for LLM wrappers.
    Ensures that all models have a uniform generate() method.
    """
    def __init__(self, model_id: str, **kwargs):
        self.model_id = model_id
        self.kwargs = kwargs
        self.model = None
        self.tokenizer = None

        # Load the model upon initialization
        self.load_model()

    @abstractmethod
    def load_model(self):
        """
        Loads the model and tokenizer (e.g., from HuggingFace).
        """
        pass

    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int = 100) -> str:
        """
        Generates a response for a single prompt.
        """
        pass

    @abstractmethod
    def batch_generate(self, prompts: List[str], max_new_tokens: int = 100) -> List[str]:
        """
        Generates responses for a list of prompts.
        Useful for batch inference during evaluation.
        """
        pass
