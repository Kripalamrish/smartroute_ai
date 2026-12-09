import os
import time
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

# Initialize Gemini client using your API key
api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

# Keywords for automatic routing across the 3 tiers
TIER_KEYWORDS = {
    "heavy": [
        "create", "generate", "make", "build", "write code", "develop",
        "design", "architect", "implement", "compose", "draft", "synthesize"
    ],
    "middle": [
        "analyze", "answer", "solve", "compare", "evaluate", "calculate",
        "debug", "optimize", "differentiate", "summarize", "reason", "predict"
    ],
    "simple": [
        "explain", "examples", "example", "define", "what is", "list",
        "meaning", "who is", "when", "where", "translate", "format"
    ]
}

def route_prompt(prompt: str):
    """Selects Heavy, Middle, or Simple tier based on prompt keywords."""
    text = prompt.lower()

    matched_heavy = [kw for kw in TIER_KEYWORDS["heavy"] if kw in text]
    if matched_heavy:
        return {
            "tier": "Heavy Tier",
            "model_name": "SmartRoute-Heavy (Gemini 2.5 Pro / Deep Reasoning)",
            "reason": f"Detected complex creation/generation intent via keyword(s): {', '.join(matched_heavy)}",
            "cost_saved": "0% (Full frontier power allocated)",
            "gemini_model": "gemini-2.5-pro",
            "system_instruction": "You are the Heavy Tier model in SmartRoute AI. Provide comprehensive, creative, production-grade outputs."
        }

    matched_middle = [kw for kw in TIER_KEYWORDS["middle"] if kw in text]
    if matched_middle:
        return {
            "tier": "Middle Tier",
            "model_name": "SmartRoute-Middle (Gemini 2.5 Flash / Analytical Engine)",
            "reason": f"Detected analytical/problem-solving intent via keyword(s): {', '.join(matched_middle)}",
            "cost_saved": "~65% cost saved vs Heavy Tier",
            "gemini_model": "gemini-2.5-flash",
            "system_instruction": "You are the Middle Tier model in SmartRoute AI. Provide clear, step-by-step analysis and problem solving."
        }

    matched_simple = [kw for kw in TIER_KEYWORDS["simple"] if kw in text]
    reason_text = (
        f"Detected basic informational intent via keyword(s): {', '.join(matched_simple)}"
        if matched_simple
        else "Standard low-complexity query routed to fast lightweight model"
    )
    return {
        "tier": "Simple Tier",
        "model_name": "SmartRoute-Simple (Gemini 2.5 Flash-Lite / Local Edge)",
        "reason": reason_text,
        "cost_saved": "~92% cost saved vs Heavy Tier",
        "gemini_model": "gemini-2.5-flash-lite",
        "system_instruction": "You are the Simple Tier model in SmartRoute AI. Give concise definitions, examples, and brief explanations."
    }

def generate_ai_response(prompt: str, route_info: dict) -> str:
    """Generates the answer using the chosen model tier."""
    if client:
        try:
            response = client.models.generate_content(
                model=route_info["gemini_model"],
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=route_info["system_instruction"],
                    temperature=0.7
                )
            )
            return response.text
        except Exception as e:
            return f"[API Notice: {str(e)}]\n\nFallback Response ({route_info['tier']}): Processed '{prompt}' using {route_info['model_name']}."
    else:
        return (
            f"[Offline Demo Mode — Set GEMINI_API_KEY for live AI answers]\n\n"
            f"Your request '{prompt}' was routed to **{route_info['tier']}** "
            f"({route_info['model_name']}) based on keyword analysis."
        )

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    start_time = time.time()
    data = request.get_json()
    user_prompt = data.get("prompt", "").strip()

    if not user_prompt:
        return jsonify({"error": "Please enter a prompt."}), 400

    route_info = route_prompt(user_prompt)
    answer = generate_ai_response(user_prompt, route_info)
    latency_ms = round((time.time() - start_time) * 1000)

    return jsonify({
        "answer": answer,
        "tier": route_info["tier"],
        "model_name": route_info["model_name"],
        "reason": route_info["reason"],
        "cost_saved": route_info["cost_saved"],
        "latency_ms": latency_ms
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)