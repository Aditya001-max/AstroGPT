import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun


class SimpleSpaceSearchAgent:
    def __init__(
        self, model_name: str = "gemini-2.0-flash-exp",
    ):
        """Initialize a simple Space Search Agent."""

        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.3,
            google_api_key="AIzaSyAm8UfqIhRxsqIw_8twCXCUuMxkBhqqhkg",
        )

        # Add DuckDuckGo search tool
        search_tool = DuckDuckGoSearchRun()
        self.llm_with_tools = self.llm.bind_tools([search_tool])

    def search(self, user_query: str) -> str:
        """
        Process user query and return space-related answer.

        Args:
            user_query (str): The user's question

        Returns:
            str: The agent's response
        """
        # Basic input validation
        if not user_query or len(user_query.strip()) < 3:
            return "Please provide a valid question."

        try:
            # Generate response using the LLM with tools
            prompt = f"""
            You are a specialized Space and Astronomy Assistant. Answer the following 
            question using your knowledge and search tools when needed.
            
            Question: {user_query}
            
            If the question is about space or astronomy (like planets, stars, galaxies, 
            space exploration, astronauts, NASA missions, etc.), provide a clear, educational 
            response with interesting facts. Use search tools for current information when helpful.
            
            If the question is NOT related to space or astronomy, politely explain that you're 
            specialized in space topics only and suggest they ask about something space-related instead.
            """

            response = self.llm_with_tools.invoke(prompt)
            return response.content

        except Exception as e:
            return f"I encountered an error: {str(e)}"


def main():
    """Example usage of the Simple Space Search Agent."""
    try:
        # Create agent
        agent = SimpleSpaceSearchAgent()

        print("🚀 Space Search Agent initialized!")
        print("Ask me anything about space, astronomy, and cosmic phenomena!")
        print("Type 'quit' to exit.\n")

        while True:
            user_input = input("Space Query: ").strip()

            if user_input.lower() in ["quit", "exit", "bye"]:
                print("Thanks for exploring space with me! 🌟")
                break

            if user_input:
                print("\n🔍 Processing your question...\n")
                response = agent.search(user_input)
                print(f"Answer: {response}\n")
                print("-" * 50 + "\n")

    except ValueError as e:
        print(f"Configuration Error: {e}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
