import streamlit as st
import google.generativeai as genai
from gtts import gTTS
from streamlit_mic_recorder import mic_recorder
import tempfile
import os
import io

# --- Configuration ---
st.set_page_config(page_title="Voice Bot Persona", layout="centered")

# --- Helper Functions ---

def load_persona():
    """Loads the persona description from persona.txt."""
    try:
        with open("persona.txt", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "You are a helpful assistant."

def transcribe_audio(audio_bytes, api_key):
    """Transcribes audio bytes using Google Gemini (Multimodal)."""
    import base64
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-pro')
        
        # Try using inline data instead of file upload
        # Encode audio bytes to base64
        audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        # Create inline data part
        audio_part = {
            "inline_data": {
                "mime_type": "audio/webm",  # Browser typically records in WebM format
                "data": audio_b64
            }
        }
        
        # Prompt for transcription
        result = model.generate_content([
            "Please transcribe what is said in this audio file exactly. Do not add any commentary or formatting.",
            audio_part
        ])
        text = result.text.strip()
        
        return text
        
    except Exception as e:
        st.error(f"Error transcribing audio with Gemini: {e}")
        return ""

def text_to_speech(text):
    """Converts text to speech using gTTS (female voice) and returns the file path."""
    if not text:
        return None
    
    # Create a temporary mp3 file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        temp_filename = fp.name
        
    try:
        tts = gTTS(text=text, lang='en', slow=False) # gTTS default is usually female-sounding
        tts.save(temp_filename)
        return temp_filename
    except Exception as e:
        st.error(f"Error generating audio: {e}")
        return None

# --- Sidebar & Setup ---
with st.sidebar:
    st.title("Settings")
    api_key = st.text_input("Enter Gemini API Key", type="password")
    st.info("Please get your API key from Google AI Studio.")

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "persona" not in st.session_state:
    st.session_state.persona = load_persona()

# --- Main Interface ---
st.title("Voice-Enabled Persona Bot")
st.write("Ask me anything about my life!")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # If there is associated audio, play it
        if "audio" in message and message["audio"]:
            st.audio(message["audio"], format="audio/mp3")

# Input Handling
# We need to handle both text and audio input.
# Streamlit reruns the script on interaction.

# 1. Audio Input
st.write("### 🎤 Voice Input")
audio_input = mic_recorder(
    start_prompt="Start Recording",
    stop_prompt="Stop Recording",
    just_once=True,
    key="recorder"
)

user_input = None

# Check if audio was recorded
if audio_input and audio_input['bytes']:
    # Check if we haven't processed this audio yet (to avoid double processing on reruns if the widget state persists)
    # However, 'just_once=True' helps. 
    # But better to rely on the fact that if we process it, we add it to messages.
    
    # Transcribe
    # We now pass the api_key because we are using Gemini for transcription
    if api_key:
        transcribed_text = transcribe_audio(audio_input['bytes'], api_key)
        if transcribed_text:
            user_input = transcribed_text
        else:
            st.warning("Sorry, I couldn't understand the audio.")
    else:
        st.warning("Please enter your API Key to use voice features.")

# 2. Text Input (Fallback/Alternative)
# Note: st.chat_input is fixed to the bottom.
chat_input_text = st.chat_input("Or type your question here...")
if chat_input_text:
    user_input = chat_input_text

# --- Processing ---
if user_input and api_key:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Display user message immediately (optional, but good for responsiveness)
    # The rerun loop above handles display, but for immediate feedback we can do:
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate Response
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-pro')
        
        # Construct prompt with persona
        # We pass the history to maintain context, but we prepend the persona
        
        conversation_history = []
        # Add system instruction (persona) - simpler to prepend to the first message or use system instruction if supported by the library version, 
        # but simple appending to history context is robust.
        
        # Let's formulate the prompt for Gemini
        # We will send the conversation history + new prompt
        
        # Format history for Gemini API
        # gemini-pro takes 'role' as 'user' or 'model'. Streamlit uses 'user'/'assistant'.
        gemini_history = []
        
        # Add system context as the first "user" message with an instruction
        system_prompt = f"System Instruction: {st.session_state.persona}\n\n---\n\nConversation:\n"
        
        full_prompt = system_prompt
        for msg in st.session_state.messages:
             role = "User" if msg["role"] == "user" else "Model"
             full_prompt += f"{role}: {msg['content']}\n"
        
        full_prompt += "Model: "

        response = model.generate_content(full_prompt)
        response_text = response.text

        # Generate Audio Response
        audio_file = text_to_speech(response_text)

        # Add assistant message to history
        st.session_state.messages.append({
            "role": "assistant", 
            "content": response_text,
            "audio": audio_file
        })

        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(response_text)
            if audio_file:
                st.audio(audio_file, format="audio/mp3")
                
        # Rerun to update the state properly and show the new messages in the loop
        st.rerun()

    except Exception as e:
        st.error(f"An error occurred: {e}")

elif user_input and not api_key:
    st.warning("Please enter your Gemini API Key in the sidebar.")

