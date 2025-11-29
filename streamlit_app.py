"""
Streamlit UI for Fireflies Meeting Intelligence Agent
======================================================
A chat interface for interacting with the Fireflies LangChain Agent
"""

import streamlit as st
import asyncio
import logging
from datetime import datetime
from fireflies_agent import FirefliesMeetingAgent
from langchain.messages import HumanMessage, AIMessage

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('streamlit_app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# Page configuration
st.set_page_config(
    page_title="Fireflies Meeting Assistant",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stTextInput > div > div > input {
        font-size: 16px;
    }
    .chat-message {
        padding: 1rem 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    .message-header {
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    /* Compact spacing for markdown content in messages */
    .chat-message p {
        margin-bottom: 0.5rem !important;
        margin-top: 0 !important;
        line-height: 1.5 !important;
    }
    .chat-message ul, .chat-message ol {
        margin-top: 0.25rem !important;
        margin-bottom: 0.5rem !important;
        padding-left: 1.5rem !important;
    }
    .chat-message li {
        margin-bottom: 0.25rem !important;
        line-height: 1.4 !important;
    }
    .chat-message h1, .chat-message h2, .chat-message h3,
    .chat-message h4, .chat-message h5, .chat-message h6 {
        margin-top: 0.5rem !important;
        margin-bottom: 0.5rem !important;
    }
    /* Remove excess spacing from Streamlit's markdown block */
    .chat-message .stMarkdown {
        margin-bottom: 0 !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
def init_session_state():
    """Initialize session state variables."""
    try:
        logger.info("Initializing session state")

        if "messages" not in st.session_state:
            st.session_state.messages = []
            logger.debug("Initialized messages list")

        if "agent" not in st.session_state:
            st.session_state.agent = None
            logger.debug("Initialized agent to None")

        if "agent_initialized" not in st.session_state:
            st.session_state.agent_initialized = False
            logger.debug("Initialized agent_initialized to False")

        if "model_provider" not in st.session_state:
            st.session_state.model_provider = "openai"
            logger.debug("Initialized model_provider to 'openai'")

        if "model_name" not in st.session_state:
            st.session_state.model_name = "gpt-5-mini"
            logger.debug("Initialized model_name to 'gpt-5-mini'")

        logger.info("Session state initialized successfully")
    except Exception as e:
        logger.error(f"Error initializing session state: {str(e)}", exc_info=True)
        st.error(f"Failed to initialize session state: {str(e)}")


async def initialize_agent(model_provider: str, model_name: str):
    """Initialize the Fireflies agent asynchronously."""
    try:
        logger.info(f"Initializing agent with provider={model_provider}, model={model_name}")
        agent = FirefliesMeetingAgent(model_provider=model_provider, model_name=model_name)
        await agent.initialize()
        logger.info("Agent initialized successfully")
        return agent, None
    except ValueError as e:
        logger.error(f"ValueError during agent initialization: {str(e)}", exc_info=True)
        return None, f"Configuration error: {str(e)}"
    except Exception as e:
        logger.error(f"Unexpected error during agent initialization: {str(e)}", exc_info=True)
        return None, f"Failed to initialize agent: {str(e)}"


async def get_agent_response(agent: FirefliesMeetingAgent, user_message: str, conversation_history):
    """Get response from the agent asynchronously."""
    try:
        logger.info(f"Getting agent response for message: {user_message[:50]}...")
        logger.debug(f"Conversation history length: {len(conversation_history) if conversation_history else 0}")

        response = await agent.query(user_message, conversation_history)

        logger.info("Agent response received successfully")
        logger.debug(f"Response contains {len(response.get('messages', []))} messages")
        return response, None
    except RuntimeError as e:
        logger.error(f"RuntimeError during agent query: {str(e)}", exc_info=True)
        return None, f"Agent not ready: {str(e)}"
    except Exception as e:
        logger.error(f"Unexpected error during agent query: {str(e)}", exc_info=True)
        return None, f"Error processing query: {str(e)}"


async def stream_agent_response(agent: FirefliesMeetingAgent, user_message: str, conversation_history):
    """Stream response from the agent asynchronously."""
    try:
        logger.info(f"Streaming agent response for message: {user_message[:50]}...")
        chunk_count = 0

        async for chunk in agent.stream_query(user_message, conversation_history):
            chunk_count += 1
            logger.debug(f"Received chunk {chunk_count}")
            yield chunk

        logger.info(f"Streaming completed with {chunk_count} chunks")
    except RuntimeError as e:
        logger.error(f"RuntimeError during streaming: {str(e)}", exc_info=True)
        yield {"error": f"Agent not ready: {str(e)}"}
    except Exception as e:
        logger.error(f"Unexpected error during streaming: {str(e)}", exc_info=True)
        yield {"error": f"Streaming error: {str(e)}"}


def display_message(role: str, content: str, timestamp: str = None):
    """Display a chat message with styling."""
    try:
        logger.debug(f"Displaying message: role={role}, timestamp={timestamp}")

        message_class = "user-message" if role == "user" else "assistant-message"
        icon = "👤" if role == "user" else "🤖"

        timestamp_str = f" - {timestamp}" if timestamp else ""

        # Create a container with custom styling
        with st.container():
            # Add header with custom HTML
            st.markdown(f"""
            <div class="chat-message {message_class}">
                <div class="message-header">{icon} {role.capitalize()}{timestamp_str}</div>
            """, unsafe_allow_html=True)

            # Use st.markdown for content with proper rendering
            st.markdown(content)

            # Close the container div
            st.markdown("</div>", unsafe_allow_html=True)

        logger.debug(f"Message displayed successfully")
    except Exception as e:
        logger.error(f"Error displaying message: {str(e)}", exc_info=True)
        st.error(f"Failed to display message: {str(e)}")


def main():
    """Main Streamlit application."""
    try:
        logger.info("Starting Streamlit application")
        init_session_state()
    except Exception as e:
        logger.critical(f"Failed to start application: {str(e)}", exc_info=True)
        st.error(f"Critical error: {str(e)}")
        return

    # Sidebar
    with st.sidebar:
        st.title("🎤 Fireflies Agent")
        st.markdown("---")

        st.subheader("Model Configuration")

        # Model provider selection
        model_provider = st.selectbox(
            "Model Provider",
            options=["openai", "google"],
            index=0 if st.session_state.model_provider == "openai" else 1,
            help="Select the LLM provider for the agent"
        )

        # Model name based on provider
        if model_provider == "openai":
            model_options = ["gpt-5-mini", "gpt-5.1"]
            default_model = "gpt-5-mini"
        else:  # google
            model_options = ["gemini-2.5-flash", "gemini-2.5-pro"]
            default_model = "gemini-2.5-flash"

        model_name = st.selectbox(
            "Model Name",
            options=model_options,
            index=0,
            help="Select the specific model to use"
        )

        # Initialize/Reinitialize button
        if st.button("Initialize Agent", type="primary", use_container_width=True):
            try:
                logger.info(f"User clicked Initialize Agent button: provider={model_provider}, model={model_name}")

                with st.spinner("Initializing agent..."):
                    agent, error = asyncio.run(initialize_agent(model_provider, model_name))

                    if error:
                        logger.warning(f"Agent initialization failed: {error}")
                        st.error(f"Failed to initialize agent: {error}")
                        st.session_state.agent_initialized = False
                    else:
                        st.session_state.agent = agent
                        st.session_state.agent_initialized = True
                        st.session_state.model_provider = model_provider
                        st.session_state.model_name = model_name
                        logger.info(f"Agent initialized successfully: {model_provider} ({model_name})")
                        st.success(f"Agent initialized with {model_provider} ({model_name})!")
            except Exception as e:
                logger.error(f"Unexpected error in Initialize Agent button handler: {str(e)}", exc_info=True)
                st.error(f"Unexpected error: {str(e)}")
                st.session_state.agent_initialized = False

        st.markdown("---")

        # Agent status
        st.subheader("Agent Status")
        if st.session_state.agent_initialized:
            st.success("✓ Agent Ready")
            st.info(f"Provider: {st.session_state.model_provider}\nModel: {st.session_state.model_name}")
        else:
            st.warning("⚠ Agent Not Initialized")
            st.info("Click 'Initialize Agent' to start")

        st.markdown("---")

        # Clear conversation button
        if st.button("Clear Conversation", use_container_width=True):
            try:
                logger.info("Clearing conversation history")
                st.session_state.messages = []
                logger.info("Conversation history cleared")
                st.rerun()
            except Exception as e:
                logger.error(f"Error clearing conversation: {str(e)}", exc_info=True)
                st.error(f"Failed to clear conversation: {str(e)}")

        st.markdown("---")

        # Quick prompts
        st.subheader("Quick Prompts")
        quick_prompts = [
            "List my meetings from the last week",
            "What were the action items from recent meetings?",
            "Search for meetings about product roadmap",
            "Summarize yesterday's team standup"
        ]

        for prompt in quick_prompts:
            if st.button(prompt, use_container_width=True, key=f"quick_{prompt}"):
                try:
                    logger.info(f"Quick prompt selected: {prompt}")
                    if st.session_state.agent_initialized:
                        st.session_state.prompt_to_send = prompt
                        logger.debug("Quick prompt queued for sending")
                    else:
                        logger.warning("Quick prompt clicked but agent not initialized")
                        st.error("Please initialize the agent first")
                except Exception as e:
                    logger.error(f"Error handling quick prompt: {str(e)}", exc_info=True)
                    st.error(f"Error: {str(e)}")

    # Main chat area
    st.title("💬 Fireflies Meeting Assistant")
    st.markdown("Ask questions about your meetings, get summaries, extract action items, and more!")

    # Display chat messages
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            role = message["role"]
            content = message["content"]
            timestamp = message.get("timestamp", "")
            display_message(role, content, timestamp)

    # Chat input
    user_input = st.chat_input(
        "Ask about your meetings...",
        disabled=not st.session_state.agent_initialized
    )

    # Handle quick prompt
    if "prompt_to_send" in st.session_state:
        user_input = st.session_state.prompt_to_send
        del st.session_state.prompt_to_send

    # Process user input
    if user_input:
        try:
            logger.info(f"Processing user input: {user_input[:100]}...")

            if not st.session_state.agent_initialized:
                logger.warning("User attempted to send message without initialized agent")
                st.error("Please initialize the agent first using the sidebar.")
                return

            # Add user message to history
            timestamp = datetime.now().strftime("%H:%M:%S")
            st.session_state.messages.append({
                "role": "user",
                "content": user_input,
                "timestamp": timestamp
            })
            logger.debug(f"User message added to history at {timestamp}")

            # Display user message
            with chat_container:
                display_message("user", user_input, timestamp)

            # Get agent response
            with st.spinner("Thinking..."):
                try:
                    # Convert session messages to LangChain format
                    conversation_history = []
                    for msg in st.session_state.messages[:-1]:  # Exclude the current user message
                        if msg["role"] == "user":
                            conversation_history.append(HumanMessage(content=msg["content"]))
                        else:
                            conversation_history.append(AIMessage(content=msg["content"]))

                    logger.debug(f"Converted {len(conversation_history)} messages to LangChain format")

                    # Get response from agent
                    response, error = asyncio.run(
                        get_agent_response(
                            st.session_state.agent,
                            user_input,
                            conversation_history
                        )
                    )

                    if error:
                        logger.error(f"Agent returned error: {error}")
                        assistant_message = f"Error: {error}"
                    else:
                        # Extract assistant's response
                        assistant_message = response["messages"][-1].content
                        logger.info(f"Agent response extracted: {len(assistant_message)} characters")

                except Exception as e:
                    logger.error(f"Error getting agent response: {str(e)}", exc_info=True)
                    assistant_message = f"Error: Failed to get response - {str(e)}"

            # Add assistant message to history
            timestamp = datetime.now().strftime("%H:%M:%S")
            st.session_state.messages.append({
                "role": "assistant",
                "content": assistant_message,
                "timestamp": timestamp
            })
            logger.debug(f"Assistant message added to history at {timestamp}")

            # Display assistant message
            with chat_container:
                display_message("assistant", assistant_message, timestamp)

            # Rerun to update the chat
            logger.info("Rerunning app to update UI")
            st.rerun()

        except Exception as e:
            logger.critical(f"Critical error processing user input: {str(e)}", exc_info=True)
            st.error(f"Critical error: {str(e)}")
            # Don't rerun on critical error to prevent infinite loops

    # Instructions if agent not initialized
    if not st.session_state.agent_initialized:
        st.info("👈 Please initialize the agent using the sidebar to start chatting!")

        st.markdown("---")
        st.subheader("What can this assistant do?")
        st.markdown("""
        - 📋 **List meetings**: Get your recent meeting transcripts
        - 🔍 **Search meetings**: Find meetings by topic or keyword
        - ✅ **Extract action items**: Identify tasks and responsibilities
        - 📝 **Summarize meetings**: Get concise meeting summaries
        - 👥 **Analyze participation**: Track speaker contributions
        - 📊 **Track topics**: Follow discussions across multiple meetings
        """)


if __name__ == "__main__":
    main()
