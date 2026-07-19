import streamlit as st
import requests

# Set the URL of your FastAPI backend
API_URL = "http://127.0.0.1:8000/chat"

# Configure the page title and layout
st.set_page_config(page_title="Atlas Chatbot", page_icon="🚲")
st.title("🚲 Atlas Agentic Assistant")
st.markdown("Ask me anything about your bike based on the manual!")

# Initialize session state to store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages on the screen
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Create the chat input box at the bottom of the screen
if prompt := st.chat_input("E.g., What is the recommended tire pressure?"):

    # 1. Display the user's message in the UI and save it to history
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Show a loading spinner while waiting for the FastAPI backend
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("*(Thinking...)*")

        try:
            # Send the exact JSON payload our FastAPI server expects
            response = requests.post(API_URL, json={"query": prompt})
            response.raise_for_status()  # Check if the request was successful

            # Extract the final answer from the JSON response
            data = response.json()
            bot_reply = data.get("response", "Error: No response found.")

            # Update the UI with the final answer
            message_placeholder.markdown(bot_reply)

            # Save the bot's response to history
            st.session_state.messages.append(
                {"role": "assistant", "content": bot_reply})

        except requests.exceptions.RequestException as e:
            # Handle connection errors (e.g., if FastAPI is not running)
            error_msg = f"⚠️ Error communicating with the API. Is your FastAPI server running? \n\nDetails: {e}"
            message_placeholder.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg})
