"""Download the open local model used by run_local_transformers.py.

Weights stay in Hugging Face's user cache and are never added to Git.
"""

from huggingface_hub import snapshot_download

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

if __name__ == "__main__":
    path = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(path)
