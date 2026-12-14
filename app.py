import json
import os
import time
import torch
import ollama
from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)

# 1. Load Semantic Embedding Model once at startup
print("Loading Semantic Embedding Model (all-MiniLM-L6-v2)...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Load Tier Dataset & Pre-Normalize Embeddings for <5ms Dot-Product Routing
DATASET_PATH = os.path.join(os.path.dirname(__file__), "tier_dataset.json")
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    TIER_DATASET = json.load(f)

TIER_EMBEDDINGS = {}
for tier_key, sentences in TIER_DATASET.items():
    TIER_EMBEDDINGS[tier_key] = embedder.encode(
        sentences, convert_to_tensor=True, normalize_embeddings=True
    )

# 3. High-Capacity, Fast Local Ollama Tier Configurations (16 GB RAM Optimized)
TIER_CONFIG = {
    "simple": {
        "tier": "Simple Tier (Local Edge)",
        "model_name": "Ollama — llama3.2:3b (3B Fast General)",
        "ollama_model": "llama3.2:3b",
        "num_ctx": 4096,
        "num_predict": -1,  # Stops naturally when complete—never truncates mid-answer
        "cost_saved": "100% API cost saved (₹0.00 local inference)",
        "system_instruction": (
            "You are the Simple Tier assistant in SmartRoute AI. "
            "Give clear, complete, direct answers. Wrap any code in ```python ... ``` "
            "with standard spaces (never escape spaces with backslashes)."
        )
    },
    "middle": {
        "tier": "Middle Tier (Local Fast Coder)",
        "model_name": "Ollama — qwen2.5-coder:1.5b (1.5B Code)",
        "ollama_model": "qwen2.5-coder:1.5b",
        "num_ctx": 8192,
        "num_predict": -1,  # Full uncut code and step-by-step explanations
        "cost_saved": "100% API cost saved (₹0.00 local inference)",
        "system_instruction": (
            "You are the Middle Tier coding and analytical model in SmartRoute AI. "
            "Provide complete, runnable code inside ```python ... ``` blocks using standard spaces "
            "and indentation—never truncate code or output escaped backslashes before spaces."
        )
    },
    "heavy": {
        "tier": "Heavy Tier (Local Pro Coder)",
        "model_name": "Ollama — qwen2.5-coder:3b (3B Deep Code)",
        "ollama_model": "qwen2.5-coder:3b",
        "num_ctx": 8192,
        "num_predict": -1,  # Full uncut multi-function architectures & scripts
        "cost_saved": "100% API cost saved (₹0.00 local inference)",
        "system_instruction": (
            "You are the Heavy Tier software architect in SmartRoute AI. "
            "Write complete, clean, runnable code inside ```language ... ``` blocks "
            "with normal spaces (never use \\ before spaces) and clear architectural explanations."
        )
    }
}

def semantic_route_prompt(prompt: str) -> dict:
    """Ultra-fast (<5ms) normalized dot-product similarity routing."""
    query_embedding = embedder.encode(
        prompt, convert_to_tensor=True, normalize_embeddings=True
    )

    tier_scores = {}
    best_anchors = {}

    for tier_key, corpus_embeddings in TIER_EMBEDDINGS.items():
        cos_scores = util.dot_score(query_embedding, corpus_embeddings)[0]
        top_k = torch.topk(cos_scores, k=min(3, len(cos_scores)))
        mean_top_score = float(top_k.values.mean().item())
        best_idx = int(top_k.indices[0].item())

        tier_scores[tier_key] = round(mean_top_score, 4)
        best_anchors[tier_key] = {
            "sentence": TIER_DATASET[tier_key][best_idx],
            "score": round(float(top_k.values[0].item()), 4)
        }

    selected_tier_key = max(tier_scores, key=tier_scores.get)
    config = TIER_CONFIG[selected_tier_key]
    top_match = best_anchors[selected_tier_key]

    reason = (
        f"Semantic Similarity: Simple={tier_scores['simple']:.2f} | "
        f"Middle={tier_scores['middle']:.2f} | Heavy={tier_scores['heavy']:.2f} — "
        f"Closest match ({top_match['score']:.2f}): \"{top_match['sentence'][:65]}...\""
    )

    return {"tier_key": selected_tier_key, **config, "reason": reason}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/route", methods=["POST"])
def route_only():
    t0 = time.time()
    data = request.get_json()
    user_prompt = data.get("prompt", "").strip()
    if not user_prompt:
        return jsonify({"error": "Please enter a prompt."}), 400

    route_info = semantic_route_prompt(user_prompt)
    route_ms = max(1, round((time.time() - t0) * 1000))
    return jsonify({**route_info, "route_ms": route_ms})

@app.route("/stream", methods=["POST"])
def stream_answer():
    data = request.get_json()
    user_prompt = data.get("prompt", "").strip()
    tier_key = data.get("tier_key", "simple")
    config = TIER_CONFIG.get(tier_key, TIER_CONFIG["simple"])

    def generate():
        try:
            stream = ollama.chat(
                model=config["ollama_model"],
                messages=[
                    {"role": "system", "content": config["system_instruction"]},
                    {"role": "user", "content": user_prompt}
                ],
                options={
                    "temperature": 0.4,
                    "num_ctx": config["num_ctx"],
                    "num_predict": config["num_predict"]
                },
                keep_alive="15m",
                stream=True
            )

            for chunk in stream:
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token.replace("\\ ", " ")

        except ollama.ResponseError as e:
            if e.status_code == 404:
                yield f"\n[Model '{config['ollama_model']}' not pulled yet. Run: ollama pull {config['ollama_model']}]"
            else:
                yield f"\n[Ollama Error: {e.error}]"
        except Exception as e:
            yield f"\n[Ollama Runtime Notice: {str(e)}]"

    return Response(stream_with_context(generate()), mimetype="text/plain")

if __name__ == "__main__":
    app.run(debug=False, port=5000)