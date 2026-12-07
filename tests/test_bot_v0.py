"""
Tests de la v0 con un LLM falso: no llaman a ninguna API ni gastan plata.

Correr con:  uv run pytest -q
"""
from __future__ import annotations

import json
import logging
import re

import pytest

import main
from forecasting_tools import (
    BinaryQuestion,
    GeneralLlm,
    MetaculusClient,
    MultipleChoiceQuestion,
)
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)
from forecasting_tools.data_models.binary_report import BinaryReport
from forecasting_tools.data_models.multiple_choice_report import MultipleChoiceReport

COST_PER_CALL = 0.01


class FakeLlm:
    """Responde según el tipo de prompt y anota cada llamada y su costo."""

    def __init__(self, binary_probabilities=None, fail_on: str | None = None):
        self.calls: list[str] = []
        self.binary_probabilities = list(binary_probabilities or [30])
        self._i = 0
        self.fail_on = fail_on
        self._last_forecast = ""

    async def invoke(self, llm_self, prompt, system_prompt=None) -> str:
        # Igual que un LLM real: frena si se pasó el tope y suma su costo.
        MonetaryCostManager.raise_error_if_limit_would_be_reached()
        MonetaryCostManager.increase_current_usage_in_parent_managers(COST_PER_CALL)
        text = str(prompt)
        self.calls.append(text)
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("falla simulada del LLM")

        if "converting text into structured data" in text or "convert text into structured data" in text:
            return self._parse(text)
        if "The options are:" in text:
            return "Razonamiento falso.\nRojo: 50%\nVerde: 30%\nAzul: 20%"
        prob = self.binary_probabilities[self._i % len(self.binary_probabilities)]
        self._i += 1
        return f"Razonamiento falso.\nProbability: {prob}%"

    @staticmethod
    def _parse(text: str) -> str:
        if "PredictedOption" in text or "option_name" in text:
            return json.dumps(
                {
                    "predicted_options": [
                        {"option_name": "Rojo", "probability": 0.5},
                        {"option_name": "Verde", "probability": 0.3},
                        {"option_name": "Azul", "probability": 0.2},
                    ]
                }
            )
        match = re.search(r"Probability: (\d+(?:\.\d+)?)%", text)
        assert match, "el parser falso no encontró la probabilidad"
        return json.dumps({"prediction_in_decimal": float(match.group(1)) / 100})


def make_binary(n: int, already_forecasted: bool = False) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"¿Pasará la cosa {n}?",
        id_of_post=1000 + n,
        id_of_question=2000 + n,
        page_url=f"https://www.metaculus.com/questions/{1000 + n}/",
        resolution_criteria="Se resuelve Sí si pasa la cosa.",
        fine_print="",
        background_info="",
        already_forecasted=already_forecasted,
    )


def make_mc() -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        question_text="¿Qué color gana?",
        id_of_post=3000,
        id_of_question=4000,
        page_url="https://www.metaculus.com/questions/3000/",
        options=["Rojo", "Verde", "Azul"],
        resolution_criteria="El color ganador.",
        fine_print="",
        background_info="",
    )


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Entorno aislado: claves falsas, carpeta temporal, sin AskNews."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("METACULUS_TOKEN", "token-falso-para-tests")
    monkeypatch.setenv("OPENROUTER_API_KEY", "clave-falsa-para-tests")
    for name in (
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET",
        "BOT_MODEL", "BOT_PARSER_MODEL", "BOT_MAX_COST_USD", "BOT_MAX_QUESTIONS",
        "BOT_PREDICTIONS", "GITHUB_STEP_SUMMARY",
    ):
        monkeypatch.delenv(name, raising=False)
    yield tmp_path
    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            root.removeHandler(h)
            h.close()


@pytest.fixture
def published(monkeypatch):
    """Reemplaza la publicación en Metaculus por una lista que anota qué se publicó."""
    sent: list[str] = []

    async def fake_publish(self, metaculus_client=None):
        sent.append(self.question.page_url)

    monkeypatch.setattr(BinaryReport, "publish_report_to_metaculus", fake_publish)
    monkeypatch.setattr(MultipleChoiceReport, "publish_report_to_metaculus", fake_publish)
    return sent


def install(monkeypatch, fake: FakeLlm, questions) -> None:
    async def invoke(llm_self, prompt, system_prompt=None):
        return await fake.invoke(llm_self, prompt, system_prompt)

    monkeypatch.setattr(GeneralLlm, "invoke", invoke)
    monkeypatch.setattr(
        MetaculusClient,
        "get_all_open_questions_from_tournament",
        lambda self, tournament_id, *a, **k: list(questions),
    )


def read_summary(tmp_path) -> dict:
    files = list((tmp_path / "bot_output").glob("summary_*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text())


# ----------------------------------------------------------------------------


def test_modo_ensayo_no_publica(env, monkeypatch, published):
    install(monkeypatch, FakeLlm([20, 30, 40, 50, 60]), [make_binary(1)])
    code = main.run(["--mode", "test_questions"])
    assert code == 0
    assert published == []
    summary = read_summary(env)
    assert summary["published"] is False
    assert summary["ok"] == 1 and summary["errors"] == 0
    assert summary["total_cost_usd"] > 0
    assert list((env / "bot_output").glob("run_*.log"))


def test_publica_solo_con_flag(env, monkeypatch, published):
    install(monkeypatch, FakeLlm(), [make_binary(1)])
    assert main.run(["--mode", "test_questions", "--publish"]) == 0
    assert published == ["https://www.metaculus.com/questions/1001/"]


def test_mediana_de_cinco_y_topes(env, monkeypatch, published):
    # La plantilla agrega binarias con la mediana: 10, 20, 30, 90, 99 -> 30%.
    install(monkeypatch, FakeLlm([10, 20, 30, 90, 99]), [make_binary(1)])
    main.run(["--mode", "test_questions"])
    row = read_summary(env)["questions"][0]
    assert row["status"] == "ok"
    assert "30" in row["prediction"]


def test_tope_1_y_99_por_ciento(env, monkeypatch, published):
    install(monkeypatch, FakeLlm([100]), [make_binary(1)])
    main.run(["--mode", "test_questions"])
    row = read_summary(env)["questions"][0]
    assert "99" in row["prediction"]


def test_multiple_choice(env, monkeypatch, published):
    install(monkeypatch, FakeLlm(), [make_mc()])
    assert main.run(["--mode", "test_questions"]) == 0
    row = read_summary(env)["questions"][0]
    assert row["question_type"] == "MultipleChoiceQuestion"


def test_error_en_una_pregunta_no_frena_las_otras(env, monkeypatch, published):
    bad = make_binary(2)
    bad.question_text = "PREGUNTA ROTA"
    install(monkeypatch, FakeLlm(fail_on="PREGUNTA ROTA"), [make_binary(1), bad, make_binary(3)])
    code = main.run(["--mode", "test_questions", "--publish"])
    summary = read_summary(env)
    assert summary["ok"] == 2 and summary["errors"] == 1
    assert code == 1  # rojo en GitHub para que se note
    assert sorted(published) == [
        "https://www.metaculus.com/questions/1001/",
        "https://www.metaculus.com/questions/1003/",
    ]
    error_row = [q for q in summary["questions"] if q["status"] == "error"][0]
    assert error_row["url"] == "https://www.metaculus.com/questions/1002/"


def test_tope_de_costo_frena_y_no_publica(env, monkeypatch, published):
    # Cada pregunta hace 5 pronósticos + 10 parseos = 15 llamadas = US$0,15.
    # Con tope de US$0,20 la primera pasa y el resto se corta.
    monkeypatch.setenv("BOT_MAX_COST_USD", "0.20")
    install(monkeypatch, FakeLlm(), [make_binary(i) for i in range(1, 5)])
    code = main.run(["--mode", "test_questions", "--publish"])
    summary = read_summary(env)
    assert summary["errors"] >= 1
    assert summary["total_cost_usd"] <= 0.20 + 15 * COST_PER_CALL
    assert len(published) == summary["ok"] < 4
    assert any("Tope de costo" in q["error"] for q in summary["questions"])
    assert code == 1


def test_max_preguntas(env, monkeypatch, published):
    install(monkeypatch, FakeLlm(), [make_binary(i) for i in range(1, 6)])
    main.run(["--mode", "test_questions", "--max-questions", "2"])
    assert len(read_summary(env)["questions"]) == 2


def test_saltea_preguntas_ya_pronosticadas_en_torneo(env, monkeypatch, published):
    qs = [make_binary(1, already_forecasted=True), make_binary(2)]
    install(monkeypatch, FakeLlm(), qs)
    # El modo torneo mira el torneo principal y MiniBench (ambos devuelven qs acá).
    main.run(["--mode", "tournament"])
    urls = [q["url"] for q in read_summary(env)["questions"]]
    assert urls == [
        "https://www.metaculus.com/questions/1002/",
        "https://www.metaculus.com/questions/1002/",
    ]


def test_sin_preguntas_termina_bien(env, monkeypatch, published):
    install(monkeypatch, FakeLlm(), [])
    assert main.run(["--mode", "test_questions"]) == 0
    assert read_summary(env)["questions"] == []


def test_falla_sin_claves(env, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit):
        main.run(["--mode", "test_questions"])


def test_sin_asknews_no_investiga(env):
    from bot_v0 import V0Config

    assert V0Config.from_env().researcher() == "no_research"


def test_con_asknews_usa_asknews(env, monkeypatch):
    from bot_v0 import V0Config

    monkeypatch.setenv("ASKNEWS_CLIENT_ID", "x")
    monkeypatch.setenv("ASKNEWS_SECRET", "y")
    assert V0Config.from_env().researcher() == "asknews/news-summaries"


def test_precio_del_modelo_registrado():
    import litellm
    from bot_v0 import DEFAULT_MODEL, register_model_prices

    register_model_prices([DEFAULT_MODEL])
    assert litellm.model_cost[DEFAULT_MODEL]["output_cost_per_token"] > 0
