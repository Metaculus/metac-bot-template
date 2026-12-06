"""Interactive viewer for saved backtest runs."""

from pathlib import Path

import pandas as pd
import streamlit as st

from metaculus_bot.backtest.analysis.data import load_runs
from metaculus_bot.backtest.analysis.summary import member_summary

st.set_page_config(page_title="Backtest viewer", layout="wide")
st.title("Backtest viewer")
st.caption("Bot source code and bot configuration objects are not stored in run-directory format 2.")
paths = st.text_input("Run directories, separated by commas")
if paths:
    runs = load_runs([Path(path.strip()) for path in paths.split(",") if path.strip()])
    arms = sorted({arm for run in runs for arm in run.metadata.get("arms", {})})
    selected_arms = st.multiselect("Arms", arms, default=arms)
    members = sorted(
        {
            (arm, model)
            for run in runs
            for arm, info in run.metadata.get("arms", {}).items()
            if arm in selected_arms
            for model in info["models"]
        }
    )
    models = st.multiselect(
        "Models", sorted({model for _, model in members}), default=sorted({model for _, model in members})
    )
    members = [member for member in members if member[1] in models]
    summaries = [member_summary(runs, member) for member in members]
    if summaries and not any(item["scored"] for item in summaries):
        st.info("No scores are available for these forecasts.")
    st.subheader("Member summary")
    st.dataframe([{key: value for key, value in summary.items() if key != "per_question"} for summary in summaries])
    comparison = {f"{item['arm']} / {item['model']}": item["mean"] for item in summaries if item["mean"] is not None}
    if comparison:
        st.bar_chart(pd.DataFrame({"spot-peer score": comparison}))
    questions = {entry.question_id: entry for run in runs for entry in run.manifest.questions}
    selected = st.selectbox("Question", sorted(questions), format_func=lambda qid: f"{qid}: {questions[qid].title}")
    if selected is not None:
        entry = questions[selected]
        st.subheader(entry.title)
        st.write("Resolution:", entry.resolution_parsed)
        for run in runs:
            for row in run.rows:
                if row.question_id != selected or (row.arm, row.model) not in members:
                    continue
                with st.expander(f"{row.arm} / {row.model} / draw {row.draw}"):
                    st.write(
                        {
                            "forecast": row.forecast,
                            "score": row.score,
                            "status": row.status,
                            "cost_usd": row.cost_usd,
                            "error": row.error,
                        }
                    )
                    st.text(row.reply_text or "")
                    prompt = run.path / "prompts" / row.arm / f"{row.question_id}.txt"
                    if prompt.exists():
                        st.text_area(
                            "Prompt",
                            prompt.read_text(encoding="utf-8"),
                            height=200,
                            key=f"{run.path}:{row.arm}:{row.model}:{row.draw}",
                        )
else:
    st.info("Enter one or more run directories to inspect saved forecasts.")
