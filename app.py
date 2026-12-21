"""Streamlit application for AI-powered virtual user simulations."""

import json
import os
import random
import re
from datetime import datetime, timezone
from statistics import mean
from typing import Any

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from groq import Groq

from database import get_all_experiments, initialize_database, save_experiment


MODEL = "openai/gpt-oss-20b"
PERSONA_SEGMENTS = {
    "College student": {
        "age_range": (18, 21),
        "occupations": ["college student", "undergraduate student"],
        "budget": "low",
        "typical_priorities": "affordable prices, discounts, student offers and value for money",
    },
    "Working professional": {
        "age_range": (25, 40),
        "occupations": ["software professional", "marketing executive", "office employee"],
        "budget": "medium to high",
        "typical_priorities": "convenience, reliability, time-saving features and smooth service",
    },
    "Senior citizen": {
        "age_range": (55, 70),
        "occupations": ["retired employee", "retired teacher", "senior consultant"],
        "budget": "medium",
        "typical_priorities": "simplicity, trust, clear information, accessibility and value",
    },
    "Business owner": {
        "age_range": (30, 60),
        "occupations": ["small business owner", "shop owner", "entrepreneur"],
        "budget": "medium to high",
        "typical_priorities": "business value, efficiency, reliability and return on investment",
    },
    "Homemaker": {
        "age_range": (25, 60),
        "occupations": ["homemaker", "household manager"],
        "budget": "low to medium",
        "typical_priorities": "household value, convenience, affordability and ease of use",
    },
}


st.set_page_config(
    page_title="Virtual User Simulation",
    page_icon="👥",
    layout="wide",
)
initialize_database()


def generate_persona(segment: str, persona_number: int) -> dict[str, Any]:
    """Create a lightweight synthetic profile for a selected user segment."""
    segment_info = PERSONA_SEGMENTS[segment]
    min_age, max_age = segment_info["age_range"]
    interests = ["shopping", "technology", "education", "finance", "healthcare", "daily essentials"]

    return {
        "persona_id": persona_number,
        "name": f"{segment.replace(' ', '')}_{random.randint(100, 999)}",
        "segment": segment,
        "age": random.randint(min_age, max_age),
        "occupation": random.choice(segment_info["occupations"]),
        "interest": random.choice(interests),
        "budget": segment_info["budget"],
        "priorities": segment_info["typical_priorities"],
    }


def extract_json(response_text: str) -> dict[str, Any]:
    """Parse JSON returned by the model, including JSON wrapped in code fences."""
    cleaned = response_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("The model did not return valid JSON.")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("The model response must be a JSON object.")
    return parsed


def simulate_persona(
    client: Groq,
    persona: dict[str, Any],
    product_name: str,
    product_description: str,
    features: list[str],
) -> dict[str, Any]:
    """Ask the Groq-hosted LLM to evaluate a product as one synthetic persona."""
    feature_list = "\n".join(f"- {feature}" for feature in features)
    prompt = f"""
You are simulating one fictional consumer for an early-stage product research exercise.
Respond from the persona's perspective. Do not claim to be a real person and do not
present the result as evidence from actual customers. Be specific and realistic.

PRODUCT
Name: {product_name}
Description: {product_description}
Features:
{feature_list}

SYNTHETIC PERSONA
{json.dumps(persona, ensure_ascii=False)}

Return ONLY one valid JSON object with exactly these keys:
{{
  "overall_reaction": "2-4 sentence first-person reaction",
  "sentiment": "Positive, Neutral, or Negative",
  "feature_feedback": [
    {{"feature": "exact feature name", "rating": 1, "reason": "short explanation"}}
  ],
  "concerns": ["specific concern"],
  "suggestions": ["practical improvement"],
  "likelihood_to_use": "High, Medium, or Low"
}}

Include one feature_feedback item for every feature provided. Ratings must be integers
from 1 to 5. Keep the language natural and make the feedback consistent with the
persona's age, occupation, budget and priorities. Do not add Markdown or text outside JSON.
""".strip()

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You generate structured, clearly labeled synthetic consumer feedback.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_completion_tokens=1200,
    )
    content = completion.choices[0].message.content or ""
    ai_result = extract_json(content)

    # Validate and normalize model output so the UI and stored data stay predictable.
    raw_feedback = ai_result.get("feature_feedback", [])
    feedback_by_feature = {}
    if isinstance(raw_feedback, list):
        for item in raw_feedback:
            if isinstance(item, dict) and item.get("feature"):
                feedback_by_feature[str(item["feature"]).strip().lower()] = item

    normalized_feedback = []
    for feature in features:
        item = feedback_by_feature.get(feature.lower(), {})
        try:
            rating = int(item.get("rating", 3))
        except (TypeError, ValueError):
            rating = 3
        normalized_feedback.append(
            {
                "feature": feature,
                "rating": max(1, min(5, rating)),
                "reason": str(item.get("reason", "No explanation was provided.")),
            }
        )

    def clean_list(value: Any, fallback: str) -> list[str]:
        if isinstance(value, list):
            return [str(entry).strip() for entry in value if str(entry).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return [fallback]

    sentiment = str(ai_result.get("sentiment", "Neutral")).title()
    if sentiment not in {"Positive", "Neutral", "Negative"}:
        sentiment = "Neutral"
    likelihood = str(ai_result.get("likelihood_to_use", "Medium")).title()
    if likelihood not in {"High", "Medium", "Low"}:
        likelihood = "Medium"

    return {
        "persona": persona,
        "overall_reaction": str(ai_result.get("overall_reaction", "No overall reaction was provided.")),
        "sentiment": sentiment,
        "feature_feedback": normalized_feedback,
        "concerns": clean_list(ai_result.get("concerns"), "No specific concerns provided."),
        "suggestions": clean_list(ai_result.get("suggestions"), "No suggestions provided."),
        "likelihood_to_use": likelihood,
    }


def display_results(results: list[dict[str, Any]], features: list[str]) -> None:
    """Render aggregate ratings and persona-by-persona feedback."""
    all_ratings = [item["rating"] for result in results for item in result["feature_feedback"]]
    average_rating = mean(all_ratings) if all_ratings else 0
    positive_count = sum(1 for result in results if result["sentiment"] == "Positive")
    high_intent_count = sum(1 for result in results if result["likelihood_to_use"] == "High")

    metric_columns = st.columns(3)
    metric_columns[0].metric("Personas simulated", len(results))
    metric_columns[1].metric("Average feature rating", f"{average_rating:.1f}/5" if all_ratings else "N/A")
    metric_columns[2].metric("Positive reactions", f"{positive_count}/{len(results)}")

    st.subheader("Feature performance")
    feature_averages = {}
    for feature in features:
        ratings = [
            item["rating"]
            for result in results
            for item in result["feature_feedback"]
            if item["feature"] == feature
        ]
        if ratings:
            feature_averages[feature] = round(mean(ratings), 2)
    if feature_averages:
        chart_data = {"Feature": list(feature_averages.keys()), "Average rating": list(feature_averages.values())}
        st.bar_chart(chart_data, x="Feature", y="Average rating")
        for feature, rating in feature_averages.items():
            st.write(f"**{feature}:** {rating}/5")

    st.subheader("Virtual user feedback")
    for result in results:
        persona = result["persona"]
        title = f"{persona['name']} · {persona['segment']} · Age {persona['age']}"
        with st.expander(title):
            st.caption(
                f"{persona['occupation']} | Budget: {persona['budget']} | "
                f"Interest: {persona['interest']}"
            )
            st.write("**Overall reaction**")
            st.write(result["overall_reaction"])
            st.write(
                f"**Sentiment:** {result['sentiment']}  |  "
                f"**Likelihood to use:** {result['likelihood_to_use']}"
            )
            st.write("**Feature ratings**")
            for item in result["feature_feedback"]:
                st.write(f"- **{item['feature']} · {item['rating']}/5:** {item['reason']}")
            st.write("**Concerns**")
            for concern in result["concerns"]:
                st.write(f"- {concern}")
            st.write("**Suggestions**")
            for suggestion in result["suggestions"]:
                st.write(f"- {suggestion}")

    st.caption(
        f"{high_intent_count} of {len(results)} simulated users indicated high likelihood to use the product. "
        "These are AI-generated opinions, not feedback collected from real customers."
    )


def render_history() -> None:
    """Show saved experiment runs from SQLite."""
    experiments = get_all_experiments()
    if not experiments:
        st.info("No saved experiments yet. Run a simulation to create your first record.")
        return

    options = {
        f"#{item['id']} · {item['product_name']} · {item['created_at']}": item
        for item in experiments
    }
    selected_label = st.selectbox("Select a saved experiment", list(options.keys()))
    selected = options[selected_label]
    st.write(f"**Product description:** {selected['product_description']}")
    st.write(f"**Features:** {', '.join(selected['features'])}")
    st.write(f"**Personas simulated:** {selected['persona_count']}")
    display_results(selected["results"], selected["features"])


st.title("👥 Virtual User Simulation Platform")
st.write(
    "Explore how different types of consumers might respond to an early-stage product "
    "using AI-generated virtual personas."
)
st.info(
    "This tool generates synthetic feedback for early exploration. Its results do not "
    "replace interviews, surveys or testing with real customers."
)

simulation_tab, history_tab = st.tabs(["New simulation", "Experiment history"])

with simulation_tab:
    st.subheader("Describe your product")
    with st.form("simulation_form"):
        product_name = st.text_input("Product name", placeholder="e.g. QuickCart")
        product_description = st.text_area(
            "Product description",
            placeholder="Describe what the product does, who it is for and what problem it solves...",
            height=120,
        )
        feature_text = st.text_area(
            "Product features (one feature per line)",
            placeholder="Free delivery\nCash on delivery\nPersonalized recommendations",
            height=110,
        )
        selected_segments = st.multiselect(
            "Choose target user segments",
            options=list(PERSONA_SEGMENTS.keys()),
            default=["College student", "Working professional", "Senior citizen"],
        )
        persona_count = st.slider("Number of virtual users", min_value=1, max_value=10, value=3)
        submitted = st.form_submit_button("Generate virtual user feedback", type="primary", use_container_width=True)

    if submitted:
        features = [line.strip() for line in feature_text.splitlines() if line.strip()]
        if not product_name.strip():
            st.error("Please enter a product name.")
        elif not product_description.strip():
            st.error("Please enter a product description.")
        elif not features:
            st.error("Please enter at least one product feature.")
        elif not selected_segments:
            st.error("Please select at least one target user segment.")
        elif len(features) > 10:
            st.error("Please limit the experiment to 10 features or fewer.")
        else:
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                st.error(
                    "GROQ_API_KEY is not configured. Add your Groq API key as an environment "
                    "variable, then restart the terminal and Streamlit."
                )
            else:
                client = Groq(api_key=api_key)
                results = []
                progress = st.progress(0, text="Preparing virtual users...")
                status = st.empty()
                try:
                    for index in range(persona_count):
                        segment = selected_segments[index % len(selected_segments)]
                        persona = generate_persona(segment, index + 1)
                        status.write(f"Simulating persona {index + 1} of {persona_count}: {segment}")
                        result = simulate_persona(
                            client,
                            persona,
                            product_name.strip(),
                            product_description.strip(),
                            features,
                        )
                        results.append(result)
                        progress.progress(
                            (index + 1) / persona_count,
                            text=f"Completed {index + 1} of {persona_count} simulations",
                        )

                    created_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
                    experiment_id = save_experiment(
                        product_name.strip(),
                        product_description.strip(),
                        features,
                        results,
                        created_at,
                    )
                    st.session_state["latest_results"] = results
                    st.session_state["latest_features"] = features
                    st.session_state["latest_experiment_id"] = experiment_id
                    status.success(f"Simulation completed and saved as experiment #{experiment_id}.")
                except Exception as error:
                    status.empty()
                    st.error(f"The simulation could not be completed: {error}")
                    st.caption("Check your API key, internet connection and Groq model availability, then try again.")

    if "latest_results" in st.session_state:
        st.divider()
        st.subheader(f"Latest results · Experiment #{st.session_state['latest_experiment_id']}")
        display_results(st.session_state["latest_results"], st.session_state["latest_features"])

with history_tab:
    st.subheader("Previously saved experiments")
    render_history()

st.divider()
st.caption(f"Powered by Groq · Model: {MODEL} · Data stored locally in SQLite")
