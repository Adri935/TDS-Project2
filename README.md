# Quiz Solver Agent

An intelligent AI agent designed to solve data-related quizzes automatically. It navigates web pages, scrapes content, analyzes data (including CSVs and audio), and submits answers.

## Features

- **Autonomous Navigation**: Navigates through quiz questions starting from a given URL.
- **Web Scraping**: Extracts text, links, and audio from pages using a robust, thread-isolated Playwright implementation.
- **Code Execution**: Safely executes Python code (with `pandas`, `numpy`, `requests`) to solve math and data analysis problems.
- **ReAct Agent**: Uses the Agno framework to reason, plan, and execute tools in a loop.
- **API Interface**: Exposes a FastAPI endpoint to trigger the quiz solver.

## Workflow

The agent follows a structured workflow to solve each quiz question:

```mermaid
graph TD
    A[Start Request] --> B[Initialize Agent & Browser];
    B --> C[Navigate to Quiz URL];
    C --> D{Page Loaded?};
    D -- Yes --> E[Scrape Page Content];
    E --> F["Analyze Content (LLM)"];
    F --> G{Need Tools?};
    G -- Yes --> H[Execute Tools];
    H --> H1[Python Code];
    H --> H2[Transcribe Audio];
    H --> H3[Analyze Image];
    H --> H4[Scrape Links];
    H1 & H2 & H3 & H4 --> F;
    G -- No --> I[Formulate Answer];
    I --> J[Submit Answer];
    J --> K{Correct?};
    K -- Yes --> L[Next Question URL];
    L --> C;
    K -- No --> M[Retry / Move to next URL if any];
```

1.  **Initialization**: The system receives a request and initializes the Playwright browser and Agno agent.
2.  **Navigation**: The agent navigates to the current quiz URL.
3.  **Observation**: The `ScrapingTool` extracts:
    - Visible text and links.
    - Audio sources (for transcription).
    - Console logs (often containing hidden clues).
    - Screenshots (for visual puzzles).
4.  **Reasoning & Execution**: The Agno agent uses an LLM (GPT-4o/Gemini) to analyze the observations and decide on actions:
    - **Math/Data**: Writes and executes Python code.
    - **Audio**: Transcribes audio files.
    - **Visuals**: Analyzes screenshots.
    - **Hidden Info**: Checks console logs or scrapes linked pages.
5.  **Submission**: The agent submits the answer to the server.
6.  **Loop**: If correct, it proceeds to the next URL; otherwise, it retries or reports failure.

## Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended for dependency management)

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install dependencies**:
    ```bash
    uv sync
    ```

3.  **Install Playwright browsers**:
    ```bash
    uv run playwright install chromium
    ```

4.  **Environment Setup**:
    Create a `.env` file based on `.env.example`:
    ```bash
    cp .env.example .env
    ```
    Fill in your API keys:
    - `AIPROXY_TOKEN`: Your AI Proxy / OpenRouter token.
    - `QUIZ_SECRET`: A secret key to secure the API endpoint.

## Usage

### 1. Start the Server

Run the FastAPI server using `uvicorn`:

```bash
uv run uvicorn main:app --reload
```

The server will start at `http://127.0.0.1:8000`.

### 2. Trigger the Quiz

Send a POST request to `/run` with the quiz details:

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.com/quiz-start",
    "email": "your-email@example.com",
    "secret": "your_quiz_secret_here"
  }'
```

**Payload Fields:**
- `url`: The starting URL of the quiz.
- `email`: The email address associated with the quiz.
- `secret`: The `QUIZ_SECRET` defined in your `.env` file (for authentication).

## Architecture

- **`main.py`**: FastAPI entry point. Handles incoming requests and spawns background tasks.
- **`agent.py`**: Core logic. Defines the `QuizAgent`, manages the browser, and orchestrates the Agno agent.
- **`tools/`**: Directory containing tool implementations:
    - `scraping.py`: Playwright-based web scraping.
    - `agno_tools.py`: Agno tool wrappers.
    - `file_tools.py`: File operations (e.g., reading PDFs, ZIPs).
    - `history_tools.py`: History operations (e.g., reading previous questions).
    - `llm_tools.py`: LLM operations (e.g., generating Python code for complicated data which can access another llm).

- **`sandbox.py`**: Secure environment for executing generated Python code.
- **`models.py`**: Pydantic models for data validation.

## Troubleshooting

- **Missing Console Logs**: If the agent misses console logs, ensure `ScrapingTool` is handling the navigation (implicit navigation) rather than manual `page.goto` calls.
- **Timeouts**: The agent has a strict timeout (default 180s per question). Ensure your LLM provider is responsive.
