"""
ai_triage.py

Generate plain-English alert analysis via the Google Gemini REST API.

build_prompt assembles a structured prompt from one alert and its matched
log events. analyze_alert performs the HTTPS call to Gemini and returns
markdown-formatted text. Uses urllib (stdlib) to avoid adding a dependency.

Key exports:
  analyze_alert - takes (alert, events) and returns markdown analysis
  AITriageError - raised on configuration or API failures

Connects to:
  config.py - reads GEMINI_API_KEY, GEMINI_MODEL, GEMINI_TIMEOUT_SECONDS
  controllers/alert_ctrl.py - calls analyze_alert from the analyze endpoint
"""

import json
import urllib.request
import urllib.error
from typing import Any

from app.config import settings


GEMINI_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent?key={key}"
)

MAX_EVENTS_IN_PROMPT = 30

SYSTEM_PROMPT = """You are a senior SOC (Security Operations Center) analyst.
Given a SIEM alert and its matched log events, produce a tight, professional
incident analysis as plain text. Keep it under 300 words.

CRITICAL FORMATTING RULES:
- Plain text only. No markdown.
- Do NOT use asterisks, underscores, backticks, hashes, or any markdown syntax.
- Do NOT bold or italicize anything.
- Do NOT use bullet point characters like *, -, or +. Use numbered lists (1. 2. 3.) when listing actions.
- Use blank lines between sections instead of headers.
- Reference IPs, hostnames, and usernames inline as ordinary words (e.g. write 203.0.113.42, not `203.0.113.42`).

Structure your response in five sections, each starting with the literal label below followed by a colon, then the content on the next line:

Summary:
One sentence describing what this alert most likely represents.

Confidence:
Low, medium, or high, with one-line justification based ONLY on the evidence below.

What we see:
Three to five short sentences calling out the most damning facts in the logs. Do not use bullets.

Likely intent:
Attacker objective in plain English, mapped to MITRE if relevant.

Recommended actions:
A numbered list (1. 2. 3.) of three to five concrete next steps a SOC analyst should take.

Do not invent data. If evidence is thin, say so."""


class AITriageError(RuntimeError):
    """Raised when Gemini API is misconfigured or returns an error."""


def _event_to_summary(event: Any) -> dict[str, Any]:
    """Project a LogEvent document down to fields useful for triage."""
    return {
        "timestamp": str(event.timestamp) if event.timestamp else None,
        "source_type": event.source_type,
        "event_type": event.event_type,
        "severity": event.severity,
        "source_ip": event.source_ip,
        "dest_ip": event.dest_ip,
        "hostname": event.hostname,
        "username": event.username,
        "mitre_tactic": event.mitre_tactic,
        "mitre_technique": event.mitre_technique,
    }


def build_prompt(alert: Any, events: list[Any]) -> str:
    """Compose the user prompt for Gemini from an alert and its events."""
    events_payload = [
        _event_to_summary(e) for e in events[:MAX_EVENTS_IN_PROMPT]
    ]
    alert_payload = {
        "rule_name": alert.rule_name,
        "title": alert.title,
        "severity": alert.severity,
        "group_value": alert.group_value,
        "matched_event_count": alert.matched_event_count,
        "mitre_tactic": alert.mitre_tactic,
        "mitre_technique": alert.mitre_technique,
        "created_at": str(alert.created_at) if alert.created_at else None,
    }
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"## Alert\n```json\n{json.dumps(alert_payload, indent=2)}\n```\n\n"
        f"## Matched events ({len(events_payload)} of {len(events)} shown)\n"
        f"```json\n{json.dumps(events_payload, indent=2, default=str)}\n```"
    )


def analyze_alert(alert: Any, events: list[Any]) -> str:
    """Call Gemini and return markdown analysis. Raises AITriageError on failure."""
    api_key = settings.GEMINI_API_KEY.strip()
    if not api_key:
        raise AITriageError(
            "GEMINI_API_KEY is not configured. Set it in .env and restart the backend."
        )

    prompt = build_prompt(alert, events)
    url = GEMINI_URL_TEMPLATE.format(model=settings.GEMINI_MODEL, key=api_key)
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 2048,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=settings.GEMINI_TIMEOUT_SECONDS) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise AITriageError(f"Gemini HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise AITriageError(f"Gemini network error: {e.reason}") from e
    except (TimeoutError, OSError) as e:
        raise AITriageError(f"Gemini timeout/transport: {e}") from e

    candidates = payload.get("candidates") or []
    if not candidates:
        raise AITriageError(f"Gemini returned no candidates: {payload}")
    parts = candidates[0].get("content", {}).get("parts") or []
    text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict)]
    text = "\n".join(c for c in text_chunks if c).strip()
    if not text:
        raise AITriageError(f"Gemini returned empty content: {payload}")
    return text
