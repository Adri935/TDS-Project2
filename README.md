# Quiz Solver Agent

An intelligent AI agent designed to solve data-related quizzes automatically. It navigates web pages, scrapes content, analyzes data (including CSVs and audio), and submits answers.

## Features

- **Autonomous Navigation**: Navigates through quiz questions starting from a given URL.
- **Web Scraping**: Extracts text, links, and audio from pages using a robust, thread-isolated Playwright implementation.
- **Code Execution**: Safely executes Python code (with `pandas`, `numpy`, `requests`) to solve math and data analysis problems.
- **ReAct Agent**: Uses the Agno framework to reason, plan, and execute tools in a loop.
- **API Interface**: Exposes a FastAPI endpoint to trigger the quiz solver.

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
    uv pip install -r requirements.txt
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
- **`tools/agno_tools.py`**: Integration of tools (scraping, sandbox) with the Agno framework.
- **`sandbox.py`**: Secure environment for executing generated Python code.
- **`models.py`**: Pydantic models for data validation.

## Development

- **Verify Scraping**: Run `python verify_scraping.py` to test the scraping tool.
- **Verify Execution**: Run `python verify_exec.py` to test the code execution sandbox.
