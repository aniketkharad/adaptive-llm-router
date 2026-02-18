from src.models.base import BaseLLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class Gemma270M(BaseLLM):
    """
    Wrapper for the Google Gemma 270M model.
    """
    def load_model(self):
        print(f"Loading {self.model_id}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model {self.model_id}: {e}")
            # In a real scenario, we might want to fail hard here or use a dummy fallback
            # depending on the dev environment.

    def generate(self, prompt: str, max_new_tokens: int = 100) -> str:
        if not self.model or not self.tokenizer:
             return "Model not loaded."

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def batch_generate(self, prompts: list[str], max_new_tokens: int = 100) -> list[str]:
        # Simple loop for now; could be optimized with batch tokenization
        return [self.generate(p, max_new_tokens) for p in prompts]

if __name__ == "__main__":
    # Example usage
    # model = Gemma270M(model_id="google/gemma-3-270m")
    # print(model.generate("Hello, world!"))
    pass
