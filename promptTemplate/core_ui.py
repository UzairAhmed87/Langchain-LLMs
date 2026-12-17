import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

chat_model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.5,
)


class ResponseFields(BaseModel):
    key_points: list[str] = Field(description="Main points as a list")
    example: str = Field(description="One simple example")
    tip: str = Field(description="One practical tip")


parser = PydanticOutputParser(pydantic_object=ResponseFields)
format_instructions = parser.get_format_instructions()

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a clear and helpful assistant. {format_instructions}",
        ),
        ("human", "{input}"),
    ]
)

st.title("Prompt Template")
user_prompt = st.text_area("Enter your prompt (one paragraph):")

if st.button("Generate") and user_prompt.strip():
    with st.spinner("Generating..."):
        result = prompt.invoke(
            {
                "input": user_prompt.strip(),
                "format_instructions": format_instructions,
            }
        )
        response = chat_model.invoke(result)
        st.write(response.content)
