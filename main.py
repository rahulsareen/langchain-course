from dotenv import load_dotenv
from langchain_ollama import ChatOllama


def main():
    load_dotenv()

    llm = ChatOllama(model="qwen3:1.7b", temparature=0)

    response = llm.invoke("say hello in one word")

    print("Hello from langchain-course!")


if __name__ == "__main__":
    main()
