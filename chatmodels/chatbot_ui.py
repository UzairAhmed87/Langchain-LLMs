import streamlit as st
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

modes = {
    "Funny": "You are a funny assistant.",
    "Pro": "You are a professional assistant.",
    "Teacher": "You are a helpful teacher.",
    "Coder": "You are a coding assistant.",
}

st.title("Chatbot")
mode = st.selectbox("Mode", list(modes.keys()))

if "messages" not in st.session_state or st.session_state.get("mode") != mode:
    st.session_state.messages = [SystemMessage(content=modes[mode])]
    st.session_state.mode = mode
    st.session_state.chat_model = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)

for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

prompt = st.chat_input("Enter a prompt:")
if prompt:
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.write(prompt)

    response = st.session_state.chat_model.invoke(st.session_state.messages)
    st.session_state.messages.append(AIMessage(content=response.content))

    with st.chat_message("assistant"):
        st.write(response.content)
