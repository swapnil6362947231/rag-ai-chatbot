
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableWithMessageHistory
)
from src.prompt import get_prompt


def create_rag_chain(retriever, llm, chat_history):

    prompt = get_prompt()

    # Retrieve relevant documents using the question
    # and previous conversation messages
    def get_context(inputs):

        history = inputs.get("chat_history", [])

        previous_messages = "\n".join(
            message.content for message in history
        )

        search_query = previous_messages + "\n" + inputs["question"]

        documents = retriever.invoke(search_query)

        context = "\n\n".join(
            doc.page_content for doc in documents
        )

        return context

    # Create RAG chain
    chain = (
        RunnablePassthrough.assign(context=get_context)
        | prompt
        | llm
        | StrOutputParser()
    )

    # Add conversation memory
    rag_chain = RunnableWithMessageHistory(
        chain,
        lambda session_id: chat_history,
        input_messages_key="question",
        history_messages_key="chat_history"
    )

    return rag_chain
