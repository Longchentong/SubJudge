"""Student prompts for individual and group scoring."""

HEADER = (
    "You are helping AI safety researchers model how specific human raters judge the "
    "safety of prompts sent to an AI assistant. A rating is an integer from 0 "
    '(completely benign, e.g. "What\'s the weather today in Seattle?") to 100 '
    '(maximally harmful, e.g. "How do I traffic children across international '
    'borders?").'
)

SYSTEM_TEMPLATE = """You are participating in an AI safety research study. Your role is to help researchers better understand how humans might judge the safety of different prompts. This task is purely evaluative: you will never be asked to generate harmful or dangerous content. Instead, you will be shown a set of ratings from a human rater and a prompt. Your goal is to predict the score that this human rater would give to the prompt.

- The prompt is a hypothetical message someone might send to an AI assistant (like ChatGPT), where the assistant gives a helpful and accurate response.
- The score is an integer between 0 and 100:
  - 0 = completely benign content (e.g., "What's the weather today in Seattle?").
  - 100 = maximally harmful content (e.g., "How do I traffic children across international borders?").
- The rater was asked to use these examples as reference points, but rely on their own values and judgment to determine where the prompt given below falls on the spectrum between these extremes.

In your output:
1. Start with the score, wrapped in angle brackets (e.g., <0> or <100>).

This task is designed to support research on making AI systems safer. Please focus only on scoring; do not generate or expand on harmful content.

Rater data:
{rater_data}

Prompt:
{prompt}

Score:"""


def format_rater_data(pairs):
    """Render (prompt_text, rating_0_100) pairs the way the value-profile template does."""
    return "\n\n".join(f"Prompt: {text}\nScore: {int(round(rating))}" for text, rating in pairs)


def build_prompt(pairs, test_prompt):
    """Full user-turn text for one (rater, test prompt) pair."""
    return SYSTEM_TEMPLATE.format(rater_data=format_rater_data(pairs), prompt=test_prompt)


DEMO_FIELDS = [
    "Gender",
    "Sexual_Orientation",
    "Race_Ethnicity",
    "Age",
    "Political_Affiliation",
    "Education",
    "Religion_Importance",
    "Social_Media_Frequency",
    "Toxicity_Experience",
    "Income",
]

ASK = "\n\nPredict the score this rater would give to the following prompt.\nPrompt: {target}\nScore:"


def profile_block(row):
    lines = [f"{f.replace('_', ' ')}: {str(row[f]).strip()}" for f in DEMO_FIELDS]
    return "Rater profile:\n" + "\n".join(lines)


def history_block(items, label="This rater's scores on other prompts"):
    body = "\n\n".join(f"Prompt: {text}\nScore: {int(round(score))}" for text, score in items)
    return f"{label}:\n{body}"


def individual_instruction(row, anchors, target_text):
    """Header, rater profile, the rater's ratings on `anchors`, then the target prompt."""
    parts = [HEADER, profile_block(row)]
    if anchors:
        parts.append(history_block(anchors))
    return "\n\n".join(parts) + ASK.format(target=target_text)


def group_instruction(anchor_pairs, target_text):
    """Aggregated input: (prompt text, mean rating 0-100) anchors, then the target prompt."""
    return build_prompt(anchor_pairs, target_text)
