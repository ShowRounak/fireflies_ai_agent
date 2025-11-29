"""
Fireflies Meeting Intelligence Agent
=====================================
A LangChain agent that queries and analyzes meeting data from Fireflies.ai
"""

import asyncio
import os
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fireflies_agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class FirefliesMeetingAgent:
    """Agent for querying and analyzing Fireflies meeting data."""

    def __init__(self, model_provider: str = "openai", model_name: Optional[str] = None):
        """
        Initialize the Fireflies Meeting Agent.

        Args:
            model_provider: "openai" or "google" (default: "openai")
            model_name: Specific model name (default: "gpt-5-mini" for OpenAI, "gemini-2.5-flash" for Google)
        """
        try:
            logger.info(f"Initializing FirefliesMeetingAgent with provider={model_provider}, model={model_name}")

            self.model_provider = model_provider
            self.model_name = model_name
            self.client: Optional[MultiServerMCPClient] = None
            self.agent = None

            # API keys validation
            logger.debug("Validating API keys")
            self.fireflies_api_key = os.environ.get("FIREFLIES_API_KEY")
            if not self.fireflies_api_key:
                logger.error("FIREFLIES_API_KEY environment variable not set")
                raise ValueError("FIREFLIES_API_KEY environment variable not set")
            logger.debug("FIREFLIES_API_KEY found")

            # Set up the LLM based on provider
            if self.model_provider == "openai":
                logger.info("Setting up OpenAI LLM")
                openai_key = os.environ.get("OPENAI_API_KEY")
                if not openai_key:
                    logger.error("OPENAI_API_KEY environment variable not set")
                    raise ValueError("OPENAI_API_KEY environment variable not set")

                self.model_name = self.model_name or "gpt-5-mini"
                logger.info(f"Using OpenAI model: {self.model_name}")

                self.llm = ChatOpenAI(
                    model=self.model_name,
                    temperature=1,
                    api_key=openai_key
                )
                logger.debug("OpenAI LLM initialized successfully")

            elif self.model_provider == "google":
                logger.info("Setting up Google Gemini LLM")
                google_key = os.environ.get("GOOGLE_API_KEY")
                if not google_key:
                    logger.error("GOOGLE_API_KEY environment variable not set")
                    raise ValueError("GOOGLE_API_KEY environment variable not set")

                self.model_name = self.model_name or "gemini-2.5-flash"
                logger.info(f"Using Google model: {self.model_name}")

                self.llm = ChatGoogleGenerativeAI(
                    model=self.model_name,
                    temperature=0,
                    google_api_key=google_key
                )
                logger.debug("Google LLM initialized successfully")

            else:
                logger.error(f"Unsupported model provider: {model_provider}")
                raise ValueError(f"Unsupported model provider: {model_provider}")

            logger.info("FirefliesMeetingAgent __init__ completed successfully")

        except ValueError as e:
            logger.error(f"ValueError in __init__: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in __init__: {str(e)}", exc_info=True)
            raise

        # System prompt for the agent
        self.system_prompt = """You are a meeting intelligence assistant with access to Fireflies.ai meeting data.

Your capabilities:
- Search and retrieve meeting transcripts
- Generate summaries of meetings
- Extract action items and decisions
- Analyze speaker participation
- Track topics across multiple meetings

Guidelines:
- Always provide specific dates and participant names when available
- Format action items with clear owners and deadlines
- Highlight key decisions and their context
- Be concise but comprehensive in summaries
- When listing meetings, include title, date, and duration
- Use bullet points for clarity
- Always gives answers in markdown format (Use headings, subheadings, bold, italic, bullet-points, numbered points, etc whenever necessary)

When responding:
- If you need to retrieve meeting data, use the available tools
- Always cite which meeting(s) you're referring to
- If a query is ambiguous, ask for clarification
- Format dates in a readable format (e.g., "December 15, 2024")
"""

    async def initialize(self):
        """Initialize the MCP client and create the agent."""
        try:
            logger.info(f"Starting agent initialization with {self.model_provider} ({self.model_name})")
            print(f"Initializing Fireflies Agent with {self.model_provider} ({self.model_name})...")

            # Configure MCP client for Fireflies
            logger.debug("Configuring MCP client for Fireflies")
            self.client = MultiServerMCPClient({
                "fireflies": {
                    "transport": "stdio",  # ← This was missing!
                    "command": "npx",
                    "args": [
                        "mcp-remote",
                        "https://api.fireflies.ai/mcp",
                        "--header",
                        f"Authorization: Bearer {self.fireflies_api_key}"
                    ]
                }
            })
            logger.debug("MCP client configured successfully")

            # Get available tools
            logger.info("Fetching tools from MCP server")
            tools = await self.client.get_tools()
            logger.info(f"Loaded {len(tools)} tools from Fireflies MCP server")
            print(f"✓ Loaded {len(tools)} tools from Fireflies MCP server")

            # Create system prompt with current datetime
            current_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            system_prompt_with_datetime = f"{self.system_prompt}\n\nCurrent date and time: {current_datetime}"

            # Create the agent with system prompt
            logger.debug("Creating LangChain agent")
            self.agent = create_agent(
                model=self.llm,
                tools=tools,
                system_prompt=system_prompt_with_datetime
            )
            logger.info("Agent created successfully")

            print("✓ Agent initialized successfully!")
            logger.info("Agent initialization completed successfully")
            return self

        except Exception as e:
            logger.error(f"Error during agent initialization: {str(e)}", exc_info=True)
            print(f"✗ Failed to initialize agent: {str(e)}")
            raise

    async def query(self, user_message: str, conversation_history: Optional[List] = None) -> Dict[str, Any]:
        """
        Send a query to the agent and get a response.

        Args:
            user_message: Natural language query about meetings
            conversation_history: Optional list of previous messages for context

        Returns:
            Dictionary with 'messages' containing the full conversation
        """
        try:
            logger.info(f"Processing query: {user_message[:100]}...")

            if not self.agent:
                logger.error("Agent not initialized when query() was called")
                raise RuntimeError("Agent not initialized. Call initialize() first.")

            # Build messages list
            messages = []

            # Add conversation history if provided
            if conversation_history:
                logger.debug(f"Adding {len(conversation_history)} messages from conversation history")
                messages.extend(conversation_history)

            # Add current user message
            messages.append(HumanMessage(content=user_message))
            logger.debug(f"Total messages to process: {len(messages)}")

            # Invoke the agent
            logger.info("Invoking agent with messages")
            response = await self.agent.ainvoke({"messages": messages})
            logger.info("Agent invocation completed successfully")
            logger.info(f"Response from Agent: {response}")
            logger.debug(f"Response contains {len(response.get('messages', []))} messages")

            return response

        except RuntimeError as e:
            logger.error(f"RuntimeError in query: {str(e)}")
            raise
        except Exception as e:
            error_message = f"Error processing query: {str(e)}"
            logger.error(f"Error in query: {error_message}", exc_info=True)
            print(f"Error: {error_message}")
            return {
                "messages": [
                    HumanMessage(content=user_message),
                    AIMessage(content=error_message)
                ]
            }

    async def stream_query(self, user_message: str, conversation_history: Optional[List] = None):
        """
        Stream the agent's response for real-time output.

        Args:
            user_message: Natural language query about meetings
            conversation_history: Optional list of previous messages for context

        Yields:
            Chunks containing the state at each step
        """
        try:
            logger.info(f"Starting stream query: {user_message[:100]}...")

            if not self.agent:
                logger.error("Agent not initialized when stream_query() was called")
                raise RuntimeError("Agent not initialized. Call initialize() first.")

            # Build messages list
            messages = []

            # Add conversation history if provided
            if conversation_history:
                logger.debug(f"Adding {len(conversation_history)} messages from conversation history")
                messages.extend(conversation_history)

            # Add current user message
            messages.append(HumanMessage(content=user_message))
            logger.debug(f"Total messages to stream: {len(messages)}")

            # Stream the response
            logger.info("Starting agent stream")
            chunk_count = 0

            async for chunk in self.agent.astream(
                {"messages": messages},
                stream_mode="values"
            ):
                chunk_count += 1
                logger.debug(f"Yielding chunk {chunk_count}")
                yield chunk

            logger.info(f"Stream query completed with {chunk_count} chunks")

        except RuntimeError as e:
            logger.error(f"RuntimeError in stream_query: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Error in stream_query: {str(e)}", exc_info=True)
            raise

    async def cleanup(self):
        """Clean up resources."""
        try:
            logger.info("Starting cleanup")

            if self.client:
                logger.debug("Cleaning up MCP client connections")
                # Close MCP client connections if needed
                pass

            logger.info("Cleanup completed successfully")

        except Exception as e:
            logger.error(f"Error during cleanup: {str(e)}", exc_info=True)


# Convenience functions for common use cases
async def get_recent_meetings(agent: FirefliesMeetingAgent, days: int = 7) -> str:
    """Get meetings from the last N days."""
    try:
        logger.info(f"Getting recent meetings for last {days} days")

        result = await agent.query(
            f"List all my meeting transcripts from the last {days} days. "
            f"Include the meeting title, date, and duration."
        )

        logger.info("Recent meetings retrieved successfully")
        return result["messages"][-1].content

    except Exception as e:
        logger.error(f"Error getting recent meetings: {str(e)}", exc_info=True)
        raise


async def search_meetings(agent: FirefliesMeetingAgent, keyword: str) -> str:
    """Search meetings for a specific keyword or topic."""
    try:
        logger.info(f"Searching meetings for keyword: {keyword}")

        result = await agent.query(
            f"Search all my meetings for discussions about '{keyword}'. "
            f"Show relevant excerpts and which meetings they're from."
        )

        logger.info(f"Meeting search for '{keyword}' completed successfully")
        return result["messages"][-1].content

    except Exception as e:
        logger.error(f"Error searching meetings for '{keyword}': {str(e)}", exc_info=True)
        raise


async def get_action_items(agent: FirefliesMeetingAgent, meeting_id: str = None) -> str:
    """Extract action items from meetings."""
    try:
        logger.info(f"Getting action items for meeting_id: {meeting_id if meeting_id else 'all recent meetings'}")

        if meeting_id:
            query = (
                f"Get the action items from meeting {meeting_id}. "
                f"Include who is responsible and any deadlines mentioned."
            )
        else:
            query = (
                "What are the action items from my recent meetings? "
                "Group them by meeting and include assignees."
            )

        result = await agent.query(query)

        logger.info("Action items retrieved successfully")
        return result["messages"][-1].content

    except Exception as e:
        logger.error(f"Error getting action items: {str(e)}", exc_info=True)
        raise


async def summarize_meeting(agent: FirefliesMeetingAgent, meeting_id: str) -> str:
    """Generate a comprehensive meeting summary."""
    try:
        logger.info(f"Generating summary for meeting: {meeting_id}")

        result = await agent.query(
            f"Generate a detailed summary of meeting {meeting_id}. Include: "
            f"1. Key discussion points "
            f"2. Decisions made "
            f"3. Action items "
            f"4. Follow-up items "
            f"5. Participant contributions"
        )

        logger.info(f"Meeting summary for {meeting_id} generated successfully")
        return result["messages"][-1].content

    except Exception as e:
        logger.error(f"Error summarizing meeting {meeting_id}: {str(e)}", exc_info=True)
        raise


# Main execution example
async def main():
    """Example usage of the Fireflies Meeting Agent."""
    try:
        logger.info("Starting main execution example")

        # Initialize agent with OpenAI (default)
        logger.info("Creating agent instance")
        agent = FirefliesMeetingAgent(model_provider="openai", model_name="gpt-5-mini")
        # Or use Google Gemini:
        # agent = FirefliesMeetingAgent(model_provider="google", model_name="gemini-2.5-flash")

        await agent.initialize()

        print("\n" + "="*70)
        print("FIREFLIES MEETING INTELLIGENCE AGENT")
        print("="*70)

        # Example queries
        examples = [
            "List my meetings from the last week",
        ]

        for query in examples:
            try:
                logger.info(f"Processing example query: {query}")

                print(f"\n{'─'*70}")
                print(f"Query: {query}")
                print('─'*70)

                response = await agent.query(query)
                # Get the last message (assistant's response)
                assistant_message = response["messages"][-1]
                print(f"\nResponse:\n{assistant_message.content}")

                logger.info("Example query completed successfully")

            except Exception as e:
                logger.error(f"Error processing example query '{query}': {str(e)}", exc_info=True)
                print(f"\nError processing query: {str(e)}")

        # Cleanup
        await agent.cleanup()
        logger.info("Main execution example completed successfully")

    except Exception as e:
        logger.critical(f"Critical error in main: {str(e)}", exc_info=True)
        print(f"\nCritical error: {str(e)}")


if __name__ == "__main__":
    asyncio.run(main())
