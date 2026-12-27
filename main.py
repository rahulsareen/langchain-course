import os

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch

load_dotenv()

llm = ChatAnthropic(
    model="claude-sonnet-5-5"
)

tools = [TavilySearch(api_key=os.getenv("TAVILY_API_KEY"))]

agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": HumanMessage(content="earch for 3 job postings for an ai engineer using langchain in the philadelphia metro area on linkedin and list their details?")})
    print(result)
    
if __name__ == "__main__":
    main()
