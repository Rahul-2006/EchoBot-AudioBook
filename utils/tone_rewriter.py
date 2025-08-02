from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import streamlit as st

@st.cache_resource
def load_model():
    model_id = "ibm-granite/granite-3.3-2b-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    return pipeline("text-generation", model=model, tokenizer=tokenizer)

tone_model = load_model()

def rewrite_text(original_text: str, tone: str) -> str:
    """
    Rewrites the given text in the specified tone using a text-generation model.
    Returns only the rewritten portion, cleaned of prompt echoes.
    """
    prompt = (
        f"Rewrite the following in a {tone} tone. "
        "Keep it concise while enhancing the emotion and style. "
        "Avoid adding new scenes, events, or characters. "
        "Also length of rewritten text shouldnt exceed the actual or original text keep the rewritten in the tone provided but not in paragraphs"
        f"Original:\n{original_text}\n\n"
        f"{tone.capitalize()} Version:"
    )
    
    # Generate response
    response = tone_model(prompt, max_new_tokens=150, do_sample=True, temperature=0.7)[0]["generated_text"]
    print("🔍 Raw model output:", response)  # Debugging

    # Extract rewritten portion
    rewritten = response.split(f"{tone.capitalize()} Version:")[-1].strip()

    return rewritten
