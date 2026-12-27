import os
from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv()


class Source(BaseModel):
    """
    Schema for source used by agent
    """

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """
    Schema for the response returned by the agent with answer and sources
    """

    answer: str = Field(description="The answer provided by the agent")
    sources: List[Source] = Field(
        default_factory=list, description="The sources used by the agent"
    )


llm = ChatAnthropic(model="claude-haiku-5-5")

tools = [TavilySearch(api_key=os.getenv("TAVILY_API_KEY"))]

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="earch for 3 job postings for an ai engineer using langchain in the philadelphia metro area on linkedin and list their details?"
            )
        }
    )
    print(result)


if __name__ == "__main__":
    main()
