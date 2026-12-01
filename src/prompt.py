
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

def get_prompt():

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a helpful AI assistant.

            Answer the user's question using the provided context
            and conversation history.

            If the answer is not available in the context,
            say: I don't know based on the provided documents.

            Context:
            {context}
            """
        ),

        MessagesPlaceholder(variable_name="chat_history"),

        ("human", "{question}")
    ])

    return prompt
