from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()

modes = {
    "funny": "You are a funny assistant.",
    "pro": "You are a professional assistant.",
    "teacher": "You are a helpful teacher.",
    "coder": "You are a coding assistant.",
}

mode = input(f"Mode ({'/'.join(modes)}): ").strip().lower() or "funny"
system_prompt = modes.get(mode, modes["funny"])

chat_model = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)
messages = [SystemMessage(content=system_prompt)]

while True:
    prompt = input("Enter a prompt: ")
    if prompt == "exit":
        break
    messages.append(HumanMessage(content=prompt))
    response = chat_model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("Assistant:", response.content)
