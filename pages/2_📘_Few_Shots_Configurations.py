import os
import json
import streamlit as st

# JSON store path
FEW_SHOT_FILE = "few_shots.json"


# Load config from JSON
def load_config():
    if os.path.exists(FEW_SHOT_FILE):
        with open(FEW_SHOT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Ensure backward compatibility (old list-only format)
            if isinstance(data, list):
                return {"few_shots": data, "guardrails": {"fallback_response": "", "rules": []}}
            return data
    return {"few_shots": [], "guardrails": {"fallback_response": "", "rules": []}}


# Save config to JSON
def save_config(data):
    with open(FEW_SHOT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# Streamlit UI
st.title("📘 Few-Shots & Guardrails Configurations")

config = load_config()
few_shots = config.get("few_shots", [])
guardrails = config.get("guardrails", {"fallback_response": "", "rules": []})

# ---- FEW SHOTS SECTION ----
st.subheader("📝 Existing Few-Shot Examples")
if few_shots:
    for i, example in enumerate(few_shots):
        with st.expander(f"Example {i + 1}: {example['user_query'][:50]}..."):
            new_query = st.text_area(f"User Query {i + 1}", example["user_query"], key=f"user_query_{i}")
            new_answer = st.text_area(f"Assistant Answer {i + 1}", example["assistant_answer"], key=f"assistant_answer_{i}")

            # Update if edited
            if new_query != example["user_query"] or new_answer != example["assistant_answer"]:
                few_shots[i]["user_query"] = new_query
                few_shots[i]["assistant_answer"] = new_answer

            # Delete option
            if st.button(f"❌ Delete Example {i + 1}", key=f"delete_{i}"):
                few_shots.pop(i)
                save_config(config)
                st.rerun()
else:
    st.info("No few-shot examples found. Add some below!")

st.subheader("➕ Add New Few-Shot Example")
with st.form("add_example_form"):
    user_query = st.text_area("User Query", "")
    assistant_answer = st.text_area("Assistant Answer", "")
    submitted = st.form_submit_button("Add Example")

    if submitted:
        if user_query.strip() and assistant_answer.strip():
            few_shots.append({
                "user_query": user_query.strip(),
                "assistant_answer": assistant_answer.strip()
            })
            config["few_shots"] = few_shots
            save_config(config)
            st.success("✅ Example added successfully!")
            st.rerun()
        else:
            st.error("❌ Both fields are required!")


# ---- GUARDRAILS SECTION ----
st.subheader("🛡️ Guardrails Settings")

fallback_response = st.text_area("Fallback Response (when query is vague or hallucination risk detected)",
                                 guardrails.get("fallback_response", ""))

rules = st.text_area("Guardrail Rules (comma-separated)",
                     ", ".join(guardrails.get("rules", [])))

if st.button("💾 Save Guardrails"):
    config["guardrails"] = {
        "fallback_response": fallback_response.strip(),
        "rules": [r.strip() for r in rules.split(",") if r.strip()]
    }
    save_config(config)
    st.success("✅ Guardrails saved!")


# ---- SAVE ALL CHANGES ----
if st.button("💾 Save All Changes"):
    config["few_shots"] = few_shots
    config["guardrails"]["fallback_response"] = fallback_response.strip()
    config["guardrails"]["rules"] = [r.strip() for r in rules.split(",") if r.strip()]
    save_config(config)
    st.success("✅ All changes saved successfully!")
