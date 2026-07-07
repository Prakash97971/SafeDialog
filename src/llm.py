from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Iterable
import os
import re
import textwrap
from dotenv import load_dotenv

from groq import Groq

load_dotenv()

def _clean_text(text: Any) -> str:
    text = "" if text is None else str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _truncate(text: str, max_chars: int = 12000) -> str:
    text = _clean_text(text)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _format_items(items: Any, limit: int = 8) -> str:
    if items is None:
        return "None"

    if isinstance(items, str):
        s = items.strip()
        return s if s else "None"

    if isinstance(items, dict):
        lines = []
        for k, v in items.items():
            lines.append(f"- {k}: {_safe_float(v):.3f}")
        return "\n".join(lines[:limit]) if lines else "None"

    if not isinstance(items, Iterable):
        return str(items)

    lines: List[str] = []
    for item in items:
        if isinstance(item, dict):
            label = item.get("label", item.get("name", item.get("text", "")))
            score = item.get("confidence", item.get("score", item.get("probability", None)))
            if score is None:
                lines.append(f"- {label}")
            else:
                lines.append(f"- {label}: {_safe_float(score):.3f}")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            lines.append(f"- {item[0]}: {_safe_float(item[1]):.3f}")
        else:
            lines.append(f"- {item}")

    return "\n".join(lines[:limit]) if lines else "None"


def _prediction_to_text(prediction: Dict[str, Any]) -> str:
    prediction = prediction or {}

    prediction_label = prediction.get("prediction", "unknown")
    safe_prob = _safe_float(prediction.get("safe_probability", 0.0))
    manip_prob = _safe_float(prediction.get("manipulative_probability", 0.0))
    risk_score = prediction.get("risk_score", manip_prob)
    techniques = prediction.get("techniques", [])
    vulnerabilities = prediction.get("vulnerabilities", [])

    return textwrap.dedent(
        f"""
        Prediction: {prediction_label}
        Risk score: {_safe_float(risk_score):.3f}
        Safe probability: {safe_prob:.3f}
        Manipulative probability: {manip_prob:.3f}

        Predicted techniques:
        {_format_items(techniques)}

        Predicted vulnerabilities:
        {_format_items(vulnerabilities)}
        """
    ).strip()


@dataclass
class SafeDialogLLM:
    """
    Groq-backed LLM helper for:
      - explanations
      - safety advice
      - summaries
      - report generation
      - chat-style replies

    Environment variables:
      GROQ_API_KEY   required
      GROQ_MODEL     optional, defaults to a reasonable chat model string
    """

    api_key: Optional[str] = None
    model_name: Optional[str] = None
    temperature: float = 0.2
    top_p: float = 0.9
    max_output_tokens: int = 1024

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Missing GROQ_API_KEY. Set it as an environment variable.")

        self.model_name = self.model_name or os.getenv("GROQ_MODEL",  "openai/gpt-oss-120b")
        self.client = Groq(api_key=self.api_key)

    def _chat(self, messages: List[Dict[str, str]], max_output_tokens: Optional[int] = None) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=max_output_tokens or self.max_output_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def build_explanation_prompt(self, dialogue: str, prediction: Dict[str, Any], max_points: int = 5) -> List[Dict[str, str]]:
        dialogue = _truncate(dialogue, max_chars=14000)
        pred_text = _prediction_to_text(prediction)

        system = (
            "You are SafeDialog, a careful and neutral conversation analysis assistant. "
            "Explain the model result using only the provided text and prediction. "
            "Be concise, grounded, and avoid overclaiming. "
            "Do not provide therapy, diagnosis, or legal advice. "
            "Do not mention chain-of-thought."
        )

        user = textwrap.dedent(
            f"""
            Model output:
            {pred_text}

            Dialogue:
            \"\"\"{dialogue}\"\"\"

            Write:
            1) a 1-sentence verdict,
            2) up to {max_points} bullet points explaining why,
            3) a final one-line caution if needed.
            """
        ).strip()

        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def build_safety_advice_prompt(self, dialogue: str, prediction: Dict[str, Any]) -> List[Dict[str, str]]:
        dialogue = _truncate(dialogue, max_chars=14000)
        pred_text = _prediction_to_text(prediction)

        system = (
            "You are SafeDialog, a safety-focused conversation assistant. "
            "Give calm, practical, non-alarmist advice. "
            "Keep it short and actionable. "
            "Do not diagnose or provide therapy/legal advice. "
            "Do not mention chain-of-thought."
        )

        user = textwrap.dedent(
            f"""
            Model output:
            {pred_text}

            Dialogue:
            \"\"\"{dialogue}\"\"\"

            Output format:
            - Risk summary
            - What to watch for
            - Recommended next step
            - If the situation seems safe, say that clearly
            """
        ).strip()

        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def build_summary_prompt(self, dialogue: str) -> List[Dict[str, str]]:
        dialogue = _truncate(dialogue, max_chars=14000)

        system = (
            "Summarize dialogues clearly and concisely. "
            "Avoid large quotes and avoid saying you are an AI."
        )
        user = textwrap.dedent(
            f"""
            Summarize this dialogue in 2-4 concise sentences.
            Focus on the main topic, the interaction dynamics, and any notable tension or persuasion.

            Dialogue:
            \"\"\"{dialogue}\"\"\"
            """
        ).strip()

        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def build_report_prompt(self, dialogue: str, prediction: Dict[str, Any]) -> List[Dict[str, str]]:
        dialogue = _truncate(dialogue, max_chars=14000)
        pred_text = _prediction_to_text(prediction)

        system = (
            "You are SafeDialog generating a professional markdown report. "
            "Use a clear, professional tone. "
            "Do not overstate certainty. "
            "Do not mention internal reasoning."
        )
        user = textwrap.dedent(
            f"""
            Create a markdown report with these sections:
            # Overview
            # Risk Assessment
            # Detected Techniques
            # Detected Vulnerabilities
            # Evidence-Based Notes
            # Recommended Action

            Rules:
            - Use the supplied model output as the source of truth for labels and probabilities.
            - Keep the language clear and professional.
            - If confidence is low, say so.

            Model output:
            {pred_text}

            Dialogue:
            \"\"\"{dialogue}\"\"\"
            """
        ).strip()

        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def build_chat_prompt(self, user_message: str, context: Optional[str] = None) -> List[Dict[str, str]]:
        user_message = _truncate(user_message, max_chars=14000)
        context = _truncate(context or "", max_chars=14000)

        system = "You are SafeDialog. Answer helpfully, briefly, and safely."

        if context:
            user = textwrap.dedent(
                f"""
                Context:
                \"\"\"{context}\"\"\"

                User message:
                \"\"\"{user_message}\"\"\"
                """
            ).strip()
        else:
            user = f"User message:\n\"\"\"{user_message}\"\"\""

        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def generate_explanation(self, dialogue: str, prediction: Dict[str, Any], max_points: int = 5) -> str:
        return self._chat(self.build_explanation_prompt(dialogue, prediction, max_points=max_points))

    def generate_safety_advice(self, dialogue: str, prediction: Dict[str, Any]) -> str:
        return self._chat(self.build_safety_advice_prompt(dialogue, prediction))

    def generate_summary(self, dialogue: str) -> str:
        return self._chat(self.build_summary_prompt(dialogue), max_output_tokens=256)

    def generate_report(self, dialogue: str, prediction: Dict[str, Any]) -> str:
        return self._chat(self.build_report_prompt(dialogue, prediction), max_output_tokens=1500)

    def generate_full_analysis(self, dialogue: str, prediction: Dict[str, Any]) -> Dict[str, str]:
        return {
            "summary": self.generate_summary(dialogue),
            "explanation": self.generate_explanation(dialogue, prediction),
            "safety_advice": self.generate_safety_advice(dialogue, prediction),
            "report": self.generate_report(dialogue, prediction),
        }

    def chat(self, user_message: str, context: Optional[str] = None, max_output_tokens: int = 512) -> str:
        return self._chat(self.build_chat_prompt(user_message, context=context), max_output_tokens=max_output_tokens)


def load_llm(
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_output_tokens: int = 1024,
) -> SafeDialogLLM:
    return SafeDialogLLM(
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=max_output_tokens,
    )


def generate_explanation(dialogue: str, prediction: Dict[str, Any], api_key: Optional[str] = None) -> str:
    return load_llm(api_key=api_key).generate_explanation(dialogue, prediction)


def generate_safety_advice(dialogue: str, prediction: Dict[str, Any], api_key: Optional[str] = None) -> str:
    return load_llm(api_key=api_key).generate_safety_advice(dialogue, prediction)


def generate_summary(dialogue: str, api_key: Optional[str] = None) -> str:
    return load_llm(api_key=api_key).generate_summary(dialogue)


def generate_report(dialogue: str, prediction: Dict[str, Any], api_key: Optional[str] = None) -> str:
    return load_llm(api_key=api_key).generate_report(dialogue, prediction)


def generate_full_analysis(dialogue: str, prediction: Dict[str, Any], api_key: Optional[str] = None) -> Dict[str, str]:
    return load_llm(api_key=api_key).generate_full_analysis(dialogue, prediction)


if __name__ == "__main__":
    sample_prediction = {
        "prediction": "manipulative",
        "safe_probability": 0.18,
        "manipulative_probability": 0.82,
        "techniques": [
            {"label": "Intimidation", "confidence": 0.91},
            {"label": "Shaming or Belittlement", "confidence": 0.77},
        ],
        "vulnerabilities": [
            {"label": "Low self-esteem", "confidence": 0.73},
        ],
    }

    sample_dialogue = (
        "You always mess things up. "
        "Nobody else would put up with you, so don't think you can leave."
    )

    llm = load_llm()
    print(llm.generate_explanation(sample_dialogue, sample_prediction))