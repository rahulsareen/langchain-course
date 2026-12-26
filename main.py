from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate


def main():
    load_dotenv()

    topic = """
    Association football, commonly known as football or soccer,[a] is a team sport played between two teams of 11 players each who mostly use their feet to kick an inflated ball around a pitch (playing field).

The objective of the game is to score more goals than the opposing team by moving the ball into the rectangular-framed goal which that team defends. Traditionally, the game has been played over two 45-minute halves, for a total match time of 90 minutes. With an estimated 250 million players active in over 200 countries and territories, it is the world's most popular sport.

Association football is played in accordance with the Laws of the Game, a set of rules that has been in effect since 1863 and maintained by the International Football Association Board (IFAB) since 1886. The game is played with a football that is 68–70 cm (27–28 in) in circumference. When the ball is in play, the players mainly use their feet, but may also use any other part of their body, except for their hands or arms, to control, strike, or pass the ball; the head, chest, and thighs are commonly used. Only the goalkeepers may use their hands and arms, but only within their own penalty area. Depending on the format of the competition, an equal number of goals scored may result in a draw being declared with 1 point awarded to each team, or the game may go into extra time or a penalty shoot-out.[4]

Internationally, association football is governed by FIFA. Under FIFA, there are six continental confederations: AFC, CAF, CONCACAF, CONMEBOL, OFC, and UEFA. National associations (e.g. the FA in England, U.S. Soccer in the United States, etc.) are responsible for managing the game in their own countries both professionally and at an amateur level, and coordinating competitions in accordance with the Laws of the Game. The most prestigious senior international competition is the FIFA World Cup. The men's World Cup is the most-viewed sporting event in the world, surpassing the Olympic Games.[5] The most prestigious competition in European club football is the UEFA Champions League, which attracts an extensive television audience worldwide. The final of the men's Champions League is the most-watched annual sporting event in the world.[6][7]

Injuries sustained while playing association football are common, with an estimated more than 2 million football-related injuries requiring emergency department visits in the United States between 2005 and 2014,[8] and an average of 6.9 injuries per 1,000 player-participations in games.[9] However, regular neuromuscular training programs, such as FIFA 11+ and NWP,[10] have been found to reduce injury rates, particularly severe injuries, by several tens of percent among both adult[11] and youth players.
    """

    summary_template = """
    Given the topic {topic}, I want you to create:
    1. A short summary
    2. Two interesting facts about topic
"""

    summary_prompt_template = PromptTemplate(
        input_variables=["topic"], template=summary_template
    )

    print(summary_prompt_template)

    llm = ChatAnthropic(
        model="claude-sonnet-5-5"
    )

    # llm = ChatOllama(
    #     model="gemma3:270m",
    #     temperature=0
    # )

    chain = summary_prompt_template | llm

    response = chain.invoke({"topic": topic})
    print(response.content)

    print("Response received successfully.")

    print(response.response_metadata)

    print("Response metadata printed successfully.")

    print(response)


if __name__ == "__main__":
    main()
