from src.prompt import get_prompt

prompt = get_prompt()

formatted_prompt = prompt.invoke({

    "context": "Python was created by Guido van Rossum.",

    "question": "Who created Python?"

})

print(formatted_prompt)