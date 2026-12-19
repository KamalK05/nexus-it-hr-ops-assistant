"""Application runtime settings loaded from environment variables and ``.env``."""

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class Settings(BaseModel):
    """Central configuration model for LLM, RAG, SQLite, JIRA, logging, and batch scheduler."""

    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    openai_embedding_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )

    # Fallback LLM providers (used by src/model/llm_factory.py)
    google_api_key: str = Field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    gemini_model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    enable_ollama_fallback: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_OLLAMA_FALLBACK", "false").lower() in ("1", "true", "yes")
    )
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2"))

    langsmith_tracing: bool = Field(
        default_factory=lambda: os.getenv("LANGSMITH_TRACING", "false").lower() in ("1", "true", "yes")
    )
    langsmith_api_key: str = Field(default_factory=lambda: os.getenv("LANGSMITH_API_KEY", ""))
    langsmith_project: str = Field(default_factory=lambda: os.getenv("LANGSMITH_PROJECT", "it-hr-ops-assistant"))
    langsmith_endpoint: str = Field(default_factory=lambda: os.getenv("LANGSMITH_ENDPOINT", ""))

    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    db_path: Path = Field(default_factory=lambda: Path(os.getenv("DB_PATH", "data/sqlite-db/it_ops.db")))
    checkpoint_db_path: Path = Field(
        default_factory=lambda: Path(os.getenv("CHECKPOINT_DB_PATH", "data/sqlite-db/checkpoints.db"))
    )
    chroma_path: Path = Field(default_factory=lambda: Path(os.getenv("CHROMA_PATH", "data/chroma_db")))
    kb_docs_dir: Path = Field(default_factory=lambda: Path(os.getenv("KB_DOCS_DIR", "data/kb_docs")))
    kb_viewer_base_url: str = Field(default_factory=lambda: os.getenv("KB_VIEWER_BASE_URL", ""))
    policy_docs_base_url: str = Field(default_factory=lambda: os.getenv("POLICY_DOCS_BASE_URL", ""))
    log_dir: Path = Field(default_factory=lambda: Path(os.getenv("LOG_DIR", "logs")))

    jira_enabled: bool = Field(
        default_factory=lambda: os.getenv("JIRA_ENABLED", "true").lower() in ("1", "true", "yes")
    )
    jira_base_url: str = Field(
        default_factory=lambda: os.getenv("JIRA_BASE_URL", "https://kamalkantshrivastava.atlassian.net")
    )
    jira_email: str = Field(default_factory=lambda: os.getenv("JIRA_EMAIL", ""))
    jira_api_token: str = Field(default_factory=lambda: os.getenv("JIRA_API_TOKEN", ""))
    jira_issue_type: str = Field(default_factory=lambda: os.getenv("JIRA_ISSUE_TYPE", "Task"))
    jira_project_key: str = Field(default_factory=lambda: os.getenv("JIRA_PROJECT_KEY", "OPS"))
    jira_it_project_key: str = Field(default_factory=lambda: os.getenv("JIRA_IT_PROJECT_KEY", "CORPIT"))
    jira_hr_project_key: str = Field(default_factory=lambda: os.getenv("JIRA_HR_PROJECT_KEY", "CORPHR"))

    batch_interval_seconds: int = Field(
        default_factory=lambda: int(os.getenv("BATCH_INTERVAL_SECONDS", "600"))
    )
    api_base_url: str = Field(
        default_factory=lambda: os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
    )
    api_host: str = Field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = Field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    enable_embedded_batch_worker: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_EMBEDDED_BATCH_WORKER", "false").lower() in ("1", "true", "yes")
    )

    ui_step_delay_seconds: float = Field(
        default_factory=lambda: float(os.getenv("UI_STEP_DELAY_SECONDS", "0.45"))
    )

    def configure_langsmith(self) -> bool:
        """Synchronizes LangSmith environment variables when tracing is enabled and valid credentials exist."""
        if (
            self.langsmith_tracing
            and self.langsmith_api_key
            and self.langsmith_api_key != "your_langsmith_api_key_here"
        ):
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
            if self.langsmith_endpoint:
                os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint
            return True
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    def validate_runtime(self) -> None:
        """Validates required runtime credentials and creates local data and log directories."""
        has_openai = bool(self.openai_api_key and self.openai_api_key != "your_openai_api_key_here")
        has_gemini = bool(self.google_api_key and self.google_api_key != "your_google_api_key_here")
        has_ollama = self.enable_ollama_fallback
        if not (has_openai or has_gemini or has_ollama):
            raise ValueError(
                "No LLM provider configured. Set OPENAI_API_KEY, GOOGLE_API_KEY, "
                "or ENABLE_OLLAMA_FALLBACK=true in your environment or .env file."
            )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.kb_docs_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.configure_langsmith()


settings = Settings()
