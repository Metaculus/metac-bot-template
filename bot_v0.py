"""
Piezas de la v0 que se agregan sobre la plantilla oficial de Metaculus.

Se mantienen fuera de main.py para que actualizar la plantilla sea fácil.
Contiene:
- Configuración por variables de entorno (modelos, tope de costo, límite de preguntas).
- Registro de precios para que el tope de costo funcione con modelos de OpenRouter
  que litellm no conoce.
- Logs a archivo (para subirlos como artifact en GitHub Actions).
- Resumen de la corrida en JSON y Markdown (una fila por pregunta).
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

# Modelo por defecto de la v0: barato y de una sola familia (OpenAI vía OpenRouter).
DEFAULT_MODEL = "openrouter/openai/gpt-5-mini"

# Precios en USD por millón de tokens (entrada, salida). litellm no conoce todos
# los modelos de OpenRouter; sin precio, el costo daría 0 y el tope no frenaría nada.
# Fuente: https://openrouter.ai/openai/gpt-5-mini (revisado 2026-12-07).
KNOWN_PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "openrouter/openai/gpt-5-mini": (0.25, 2.00),
    "openrouter/openai/gpt-5-nano": (0.05, 0.40),
}

OUTPUT_DIR = Path("bot_output")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"❌  {name} debe ser un número, llegó: {raw!r}")


def _env_int_or_none(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"❌  {name} debe ser un entero, llegó: {raw!r}")
    return value if value > 0 else None


@dataclass
class V0Config:
    model: str = DEFAULT_MODEL
    parser_model: str = DEFAULT_MODEL
    predictions_per_question: int = 5
    max_cost_usd: float = 1.0
    max_questions: int | None = None
    use_asknews: bool = False

    @classmethod
    def from_env(cls) -> "V0Config":
        model = os.getenv("BOT_MODEL", "").strip() or DEFAULT_MODEL
        return cls(
            model=model,
            parser_model=os.getenv("BOT_PARSER_MODEL", "").strip() or model,
            predictions_per_question=int(_env_float("BOT_PREDICTIONS", 5)),
            max_cost_usd=_env_float("BOT_MAX_COST_USD", 1.0),
            max_questions=_env_int_or_none("BOT_MAX_QUESTIONS"),
            use_asknews=bool(
                os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET")
            ),
        )

    def researcher(self) -> str:
        # Sin claves de AskNews no investigamos: el buscador por defecto de la
        # plantilla (gpt-4o-search-preview) es caro y no está en el diseño v0.
        return "asknews/news-summaries" if self.use_asknews else "no_research"


def register_model_prices(models: Sequence[str]) -> None:
    """Le enseña a litellm el precio de los modelos que no conoce."""
    import litellm

    for model in set(models):
        if model in litellm.model_cost:
            continue
        price = KNOWN_PRICES_PER_MILLION.get(model)
        if price is None:
            logger.warning(
                f"No sé el precio de {model}: el tope de costo puede no funcionar. "
                "Agregalo en KNOWN_PRICES_PER_MILLION (bot_v0.py)."
            )
            continue
        cost_in, cost_out = price
        litellm.register_model(
            {
                model: {
                    "input_cost_per_token": cost_in / 1_000_000,
                    "output_cost_per_token": cost_out / 1_000_000,
                    "litellm_provider": "openrouter",
                    "mode": "chat",
                }
            }
        )


def setup_logging(run_id: str) -> Path:
    """Logs a la consola y a un archivo dentro de bot_output/."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    log_path = OUTPUT_DIR / f"run_{run_id}.log"
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    return log_path


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass
class QuestionRow:
    url: str
    status: str  # "ok" o "error"
    question_type: str = ""
    prediction: str = ""
    cost_usd: float = 0.0
    minutes: float = 0.0
    minor_errors: int = 0
    error: str = ""


@dataclass
class RunSummary:
    run_id: str
    mode: str
    published: bool
    model: str
    researcher: str
    max_cost_usd: float
    rows: list[QuestionRow] = field(default_factory=list)
    # Costo medido para toda la corrida (incluye preguntas que fallaron a mitad).
    run_cost_usd: float | None = None

    @property
    def total_cost(self) -> float:
        if self.run_cost_usd is not None:
            return self.run_cost_usd
        return sum(r.cost_usd for r in self.rows)

    @property
    def n_ok(self) -> int:
        return sum(1 for r in self.rows if r.status == "ok")

    @property
    def n_error(self) -> int:
        return sum(1 for r in self.rows if r.status == "error")

    def all_failed(self) -> bool:
        return bool(self.rows) and self.n_ok == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "published": self.published,
            "model": self.model,
            "researcher": self.researcher,
            "max_cost_usd": self.max_cost_usd,
            "total_cost_usd": round(self.total_cost, 5),
            "ok": self.n_ok,
            "errors": self.n_error,
            "questions": [r.__dict__ for r in self.rows],
        }

    def to_markdown(self) -> str:
        pub = "sí" if self.published else "no (modo ensayo)"
        lines = [
            f"## Corrida {self.run_id} ({self.mode})",
            "",
            f"- Publicó en Metaculus: **{pub}**",
            f"- Modelo: `{self.model}` · Investigación: `{self.researcher}`",
            f"- Preguntas: {self.n_ok} bien, {self.n_error} con error",
            f"- Costo estimado: US${self.total_cost:.4f} (tope US${self.max_cost_usd:.2f})",
        ]
        if self.n_ok and self.total_cost == 0:
            lines.append(
                "- ⚠️ El costo dio 0: puede que el precio del modelo no esté registrado "
                "y el tope no esté funcionando."
            )
        if self.rows:
            lines += [
                "",
                "| Pregunta | Estado | Tipo | Pronóstico | Costo US$ |",
                "|---|---|---|---|---|",
            ]
            for r in self.rows:
                detail = r.prediction if r.status == "ok" else r.error[:160]
                # La URL ya está en su columna; no repetirla en el error.
                detail = detail.replace(f"Error while processing question url: '{r.url}': ", "")
                detail = detail.replace("|", "/").replace("\n", " ")
                lines.append(
                    f"| {r.url} | {r.status} | {r.question_type} | {detail} | {r.cost_usd:.4f} |"
                )
        else:
            lines += ["", "No había preguntas nuevas para pronosticar."]
        return "\n".join(lines) + "\n"

    def write(self) -> tuple[Path, Path]:
        OUTPUT_DIR.mkdir(exist_ok=True)
        json_path = OUTPUT_DIR / f"summary_{self.run_id}.json"
        md_path = OUTPUT_DIR / f"summary_{self.run_id}.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
        md_path.write_text(self.to_markdown())
        step_summary = os.getenv("GITHUB_STEP_SUMMARY")
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as f:
                f.write(self.to_markdown())
        return json_path, md_path


def _readable_prediction(prediction: Any) -> str:
    try:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        return str(DataOrganizer.get_readable_prediction(prediction))[:200]
    except Exception:
        return str(prediction)[:200]


def build_summary(
    reports: Sequence[Any],
    *,
    run_id: str,
    mode: str,
    published: bool,
    config: V0Config,
) -> RunSummary:
    from forecasting_tools import ForecastReport

    summary = RunSummary(
        run_id=run_id,
        mode=mode,
        published=published,
        model=config.model,
        researcher=config.researcher(),
        max_cost_usd=config.max_cost_usd,
    )
    for r in reports:
        if isinstance(r, ForecastReport):
            summary.rows.append(
                QuestionRow(
                    url=r.question.page_url,
                    status="ok",
                    question_type=type(r.question).__name__,
                    prediction=_readable_prediction(r.prediction),
                    cost_usd=float(r.price_estimate or 0),
                    minutes=round(float(r.minutes_taken or 0), 2),
                    minor_errors=len(r.errors),
                )
            )
        elif isinstance(r, BaseException):
            msg = f"{type(r).__name__}: {r}"
            url = ""
            # forecasting-tools antepone "Error while processing question url: '<url>'"
            if "url: '" in msg:
                url = msg.split("url: '", 1)[1].split("'", 1)[0]
            if "HardLimitExceededError" in msg:
                msg = "Tope de costo alcanzado (no se publicó). " + msg
            summary.rows.append(QuestionRow(url=url, status="error", error=msg[:500]))
    return summary
