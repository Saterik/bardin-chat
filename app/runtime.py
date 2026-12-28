"""Application runtime wiring: DB, sources, LLM, Telegram, workers."""

from __future__ import annotations

from .analysis import AnalysisService
from .config import Settings
from .db import Database
from .enrichment import Enricher
from .llm import LLMClient
from .messaging import MessageService
from .pipeline import LeadPipeline, OutreachService
from .ratelimit import SendGate
from .search_service import SearchService
from .sources.http import HttpClient
from .sources.websearch import DuckDuckGoSource
from .telegram_runtime import TelegramRuntime
from .workers import WorkerManager


class AppRuntime:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.ensure_dirs()
        self.db = Database(settings.db_path)
        self.http = HttpClient()
        self.llm = LLMClient(
            settings.nvidia_api_key,
            settings.nvidia_base_url,
            settings.nvidia_model,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries,
            max_tokens=settings.llm_max_tokens,
            disable_thinking=settings.llm_disable_thinking,
            fallback_model=settings.nvidia_fallback_model,
            fallback_model_2=settings.nvidia_fallback_model_2,
            on_model_fallback=lambda old, new: self.db.log(
                None, None, "llm_model_fallback",
                f"Модель «{old}» недоступна для этого API-ключа — автоматически переключились на «{new}»",
                level="warn",
            ),
        )
        saved_model = self.db.get_setting("llm_model")
        if saved_model and saved_model in self.llm.configured_models:
            self.llm.set_model(saved_model)
        self.runtime = TelegramRuntime(settings, self.db)
        self.websearch = DuckDuckGoSource(self.http)
        self.enricher = Enricher(self.db, self.http, settings, self.websearch, tg_runtime=self.runtime)
        self.analysis_service = AnalysisService(self.db, settings)
        self.message_service = MessageService(self.db, settings)
        self.gate = SendGate(self.db, settings)
        self.outreach = OutreachService(self.db, settings, self.runtime, self.gate)
        self.runtime.on_incoming = self.outreach.process_incoming
        self.pipeline = LeadPipeline(
            self.db, settings, self.enricher, self.analysis_service, self.message_service, self.outreach
        )
        self.search_service = SearchService(
            self.db, self.http, settings, websearch=self.websearch
        )
        self.workers = WorkerManager(self)
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        try:
            self.runtime.start()
        except Exception as exc:  # noqa: BLE001
            self.db.log(None, None, "telegram_runtime", f"Telegram runtime не запущен: {str(exc)[:200]}", level="warn")
        self.workers.start()

    def shutdown(self) -> None:
        if not self._started:
            return
        self._started = False
        try:
            self.workers.shutdown()
        finally:
            try:
                self.runtime.stop()
            finally:
                self.http.close()
                self.llm.close()
