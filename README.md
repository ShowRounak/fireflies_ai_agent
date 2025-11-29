# Fireflies Meeting Intelligence Agent

A powerful LangChain-based agent with Streamlit UI for querying and analyzing your Fireflies.ai meeting data using natural language.

## Features

- **Natural Language Queries**: Ask questions about your meetings in plain English
- **Multiple LLM Support**: Choose between OpenAI (gpt-5-mini, gpt-5.1) or Google (Gemini 2.5 Flash, Gemini 2.5 Pro)
- **Meeting Search**: Find specific meetings by keywords or topics
- **Action Items Extraction**: Automatically extract tasks and responsibilities
- **Meeting Summaries**: Generate concise summaries of your meetings
- **Interactive Chat UI**: User-friendly Streamlit interface with conversation history
- **Quick Prompts**: Pre-configured common queries for faster access

## Architecture

```
┌─────────────────────────────────────────────┐
│         Streamlit Web Interface             │
│  (Chat UI, Model Selection, Quick Prompts)  │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│      Fireflies LangChain Agent              │
│  • OpenAI gpt-5-mini / Google Gemini       │
│  • Conversation Management                  │
│  • System Prompt Configuration              │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│       LangChain MCP Adapters                │
│  (MultiServerMCPClient)                     │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│       Fireflies MCP Server                  │
│                                             │
│  • get_transcripts                          │
│  • get_transcript_details                   │
│  • search_transcripts                       │
│  • generate_summary                         │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│         Fireflies.ai API                    │
│  (Meeting Data & Transcripts)               │
└─────────────────────────────────────────────┘
```

## Prerequisites

### 1. Node.js (Required for MCP Server)

- Node.js v18+ recommended
- Check: `node --version`
- Download: [nodejs.org](https://nodejs.org/)

### 2. Python 3.10+

- Check: `python --version`
- Download: [python.org](https://www.python.org/)

### 3. API Keys

You'll need at least:
- **Fireflies API Key** (required)
- **OpenAI API Key** OR **Google API Key** (choose one)

## Installation

### Step 1: Clone or Download the Repository

```bash
cd "f:\fireflies agent"
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On Linux/Mac:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

1. Copy the example environment file:
   ```bash
   copy .env.example .env
   ```

2. Edit `.env` and add your API keys:
   ```env
   FIREFLIES_API_KEY=your_fireflies_api_key_here
   OPENAI_API_KEY=your_openai_api_key_here
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Usage

### Running the Streamlit UI

```bash
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

### Using the Streamlit Interface

1. **Initialize Agent**:
   - Select your preferred model provider (OpenAI or Google)
   - Choose the specific model
   - Click "Initialize Agent"

2. **Start Chatting**:
   - Type your query in the chat input
   - Or use Quick Prompts for common queries

3. **Example Queries**:
   - "List my meetings from the last week"
   - "What action items came from yesterday's standup?"
   - "Search for meetings about product roadmap"
   - "Summarize the Q4 planning meeting"

### Using the Agent Programmatically

```python
import asyncio
from fireflies_agent import FirefliesMeetingAgent

async def main():
    # Initialize with OpenAI
    agent = FirefliesMeetingAgent(
        model_provider="openai",
        model_name="gpt-5-mini"
    )

    # Or initialize with Google Gemini
    # agent = FirefliesMeetingAgent(
    #     model_provider="google",
    #     model_name="gemini-2.5-flash"
    # )

    await agent.initialize()

    # Query the agent
    response = await agent.query("List my meetings from last week")
    print(response["messages"][-1].content)

    # Cleanup
    await agent.cleanup()

if __name__ == "__main__":
    asyncio.run(main())
```

## Available Tools

The agent has access to these Fireflies MCP tools:

### 1. `fireflies_get_transcripts`
Get a list of meeting transcripts with optional date filtering.

**Parameters:**
- `limit`: Max number of transcripts
- `from_date`: Start date (YYYY-MM-DD)
- `to_date`: End date (YYYY-MM-DD)

### 2. `fireflies_get_transcript_details`
Get comprehensive details about a specific transcript.

**Parameters:**
- `transcript_id`: The transcript ID

**Returns:** Full transcript, attendees, duration, AI summary, etc.

### 3. `fireflies_search_transcripts`
Search across all transcripts for keywords.

**Parameters:**
- `query`: Search term
- `limit`: Max results

### 4. `fireflies_generate_summary`
Generate AI summaries of meetings.

**Parameters:**
- `transcript_id`: The transcript to summarize
- `format`: "bullet" or "paragraph"

## Example Use Cases

### 1. Weekly Review
```
"Summarize all my meetings from this week and highlight key decisions"
```

### 2. Action Item Tracking
```
"What action items were assigned to me across all recent meetings?"
```

### 3. Topic Research
```
"Search for all discussions about the new product launch and summarize the main points"
```

### 4. Meeting Analysis
```
"Who participated most in yesterday's team standup and what were their main contributions?"
```

## Project Structure

```
fireflies agent/
├── fireflies_agent.py          # Core agent implementation
├── streamlit_app.py             # Streamlit UI
├── .env.example                 # Environment variables template
├── .env                         # Your API keys (create this)
├── requirements.txt             # Python dependencies (optional)
└── README.md                    # This file
```


## License

This project is provided as-is for educational and development purposes.

## Resources

- [Fireflies.ai API Documentation](https://docs.fireflies.ai)
- [LangChain Documentation](https://docs.langchain.com)
- [MCP Specification](https://modelcontextprotocol.io)
- [Streamlit Documentation](https://docs.streamlit.io)


## Contributing

Feel free to enhance this project:
- Add new features
- Improve error handling
- Enhance UI/UX
- Add tests
- Improve documentation

---

Made with ❤️ using LangChain, Fireflies MCP, and Streamlit
