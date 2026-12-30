import asyncio
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

# Ensure the project root is importable when launched via `streamlit run frontend/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="Research Paper Explainer",
    page_icon="📄",
    layout="wide",
)


def _load_streamlit_secrets_into_env() -> None:
    """Expose Streamlit Community Cloud secrets as env vars before Settings initializes."""
    try:
        secrets = st.secrets
    except Exception:
        return

    for key in (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_MODEL",
    ):
        try:
            if key in secrets and secrets[key]:
                os.environ.setdefault(key, str(secrets[key]).strip())
        except Exception:
            continue


_load_streamlit_secrets_into_env()

from pydantic import BaseModel
from agents import InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered

from app.config.logging_config import setup_logging
from app.config.model_options import MODEL_OPTIONS
from app.config.model_options import GROQ_FREE_TIER_LIMITS
from app.config.models import has_api_key_for, resolve_api_key
from app.config.request_key import provider_of, set_request_llm
from app.services.model_check import check_model
from app.config.settings import STORAGE_DIR, get_settings
from app.services import PaperStorageService
from app.workflows import (
    critical_review,
    doubt_solver,
    math_diagram,
    orchestrator_workflow,
    paper_analysis,
    professor_explanation,
    quiz_workflow,
    researcher_explanation,
)
from ingestion.paper_processor import PaperProcessor
from ingestion.pdf_parser import PDFParserError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


SESSIONS_DIR = STORAGE_DIR / "sessions"
SESSION_IDLE_SECONDS = 24 * 60 * 60  # folders untouched this long are deleted


@st.cache_resource
def _init_app() -> None:
    setup_logging()


def _session_dir() -> Path:
    """Folder for this browser session's uploads and chat history.

    Each page load (including a refresh) gets a new session, so earlier uploads and
    chats are not shown, and visitors on the same server never share data.
    """
    if "app_session_id" not in st.session_state:
        st.session_state["app_session_id"] = uuid.uuid4().hex
    session_dir = SESSIONS_DIR / st.session_state["app_session_id"]
    session_dir.mkdir(parents=True, exist_ok=True)
    # Touch the folder so an active session is not pruned.
    os.utime(session_dir)
    _prune_idle_sessions()
    return session_dir


def _prune_idle_sessions() -> None:
    if not SESSIONS_DIR.is_dir():
        return
    cutoff = time.time() - SESSION_IDLE_SECONDS
    for folder in SESSIONS_DIR.iterdir():
        if folder.is_dir() and folder.stat().st_mtime < cutoff:
            shutil.rmtree(folder, ignore_errors=True)


def _run_async(coro: Any) -> Any:
    return asyncio.run(coro)


def _format_output(output: Any) -> str:
    if isinstance(output, BaseModel):
        return output.model_dump_json(indent=2)
    return str(output)


def _handle_agent_error(exc: Exception) -> None:
    text = str(exc).lower()
    if "ratelimit" in type(exc).__name__.lower() or "rate limit" in text or "429" in text:
        st.warning(
            "Rate limit reached for this model or key. Wait a minute and try again, "
            "or pick another model in the sidebar."
        )
    elif isinstance(exc, InputGuardrailTripwireTriggered):
        info = exc.guardrail_result.output.output_info
        reason = info.get("reason", "Input rejected by guardrail.") if isinstance(info, dict) else str(info)
        st.warning(f"Blocked by input guardrail: {reason}")
    elif isinstance(exc, OutputGuardrailTripwireTriggered):
        st.error("Generated response failed output safety validation. Please try again.")
    else:
        st.error(f"Error: {exc}")


def render_analysis(analysis: dict[str, Any]) -> None:
    st.subheader("Problem Statement")
    st.write(analysis["problem_statement"])

    st.subheader("Research Objectives")
    for item in analysis["research_objectives"]:
        st.markdown(f"- {item}")

    st.subheader("Proposed Methodology")
    st.write(analysis["proposed_methodology"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Key Contributions")
        for item in analysis["key_contributions"]:
            st.markdown(f"- {item}")
    with col2:
        st.subheader("Main Findings")
        for item in analysis["main_findings"]:
            st.markdown(f"- {item}")

    st.subheader("Limitations")
    for item in analysis["limitations"]:
        st.markdown(f"- {item}")


def main() -> None:
    st.title("Research Paper Explainer")
    st.caption("Upload a research paper PDF and explore it with specialized AI agents.")

    _init_app()
    session_dir = _session_dir()
    storage = PaperStorageService(base_dir=session_dir / "papers")

    # Sidebar: model, API keys, upload, paper selector, and analysis trigger
    with st.sidebar:
        st.header("Model")
        default_model = get_settings().gemini_model
        options = list(dict.fromkeys([default_model, *MODEL_OPTIONS]))
        model_name = st.selectbox(
            "Model",
            options=options,
            index=0,
            key="llm_model",
            help="Gemini and Groq models are supported. Each needs its provider's key below.",
        )

        st.header("API keys")
        st.caption(
            "Kept in memory for this browser session only. Never written to disk or logs. "
            "Leave a key blank to use the server's secret for that provider, if one is set."
        )
        gemini_key = st.text_input(
            "Gemini API key",
            type="password",
            key="gemini_api_key_input",
            placeholder="Paste your Gemini API key",
        )
        groq_key = st.text_input(
            "Groq API key",
            type="password",
            key="groq_api_key_input",
            placeholder="Paste your Groq API key",
        )

        # Each Streamlit run gets the model and keys for this visitor only.
        set_request_llm(model_name, {"gemini": gemini_key, "groq": groq_key})
        has_key = has_api_key_for(model_name)
        provider_label = provider_of(model_name).capitalize()
        if has_key:
            st.caption(f"Ready: {provider_label} key available for `{model_name}`.")
        else:
            st.warning(
                f"Enter a {provider_label} API key to run the AI agents with `{model_name}`. "
                "Uploading and viewing PDFs works without one."
            )

        if st.button("Check key and model", use_container_width=True):
            with st.spinner("Sending a test request..."):
                status, message = _run_async(check_model(model_name, resolve_api_key(model_name)))
            if status == "ok":
                st.success(message)
            elif status == "rate_limit":
                st.warning(message)
            else:
                st.error(message)

        if provider_of(model_name) == "groq":
            limit = GROQ_FREE_TIER_LIMITS.get(model_name)
            if limit:
                st.caption(f"Groq free-tier limit for this model: {limit}. Limits change; see your Groq account's limits page.")

        st.divider()
        st.header("Papers")

        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
        if uploaded_file is not None and st.button("Upload & Process", use_container_width=True):
            raw_bytes = uploaded_file.getvalue()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                st.error("PDF exceeds the 20 MB upload limit.")
            else:
                with st.spinner("Parsing PDF and extracting sections..."):
                    try:
                        paper_id = storage.sanitize_paper_id(uploaded_file.name)
                        pdf_path = storage.save_pdf(paper_id, raw_bytes)
                        try:
                            processed = PaperProcessor().process(pdf_path)
                        except PDFParserError:
                            pdf_path.unlink(missing_ok=True)
                            raise
                        storage.save_processed_paper(paper_id, processed)
                        st.session_state["selected_paper_id"] = paper_id
                        st.success(
                            f"Processed '{processed.file_name}' "
                            f"({processed.page_count} pages, {len(processed.sections)} sections)."
                        )
                    except Exception as exc:
                        st.error(f"Failed to process PDF: {exc}")

        if st.button("Clear papers and chats", use_container_width=True):
            # Remove this session's uploads, analyses and chat history, and reset the page state.
            shutil.rmtree(session_dir, ignore_errors=True)
            keep = {"app_session_id", "llm_model", "gemini_api_key_input", "groq_api_key_input"}
            for key in list(st.session_state.keys()):
                if key not in keep:
                    del st.session_state[key]
            st.rerun()

        st.divider()
        papers = storage.list_papers()
        if not papers:
            st.info("No papers uploaded yet. Upload a PDF above to begin.")
            st.stop()

        paper_ids = [p["paper_id"] for p in papers]
        labels = {
            p["paper_id"]: (
                f"{p['metadata'].title if p.get('metadata') and p['metadata'].title else p['paper_id']} "
                f"{'✅' if p.get('has_analysis') else '⏳'}"
            )
            for p in papers
        }
        default_idx = 0
        if st.session_state.get("selected_paper_id") in paper_ids:
            default_idx = paper_ids.index(st.session_state["selected_paper_id"])

        selected_id = st.selectbox(
            "Select a paper",
            options=paper_ids,
            index=default_idx,
            format_func=lambda pid: labels[pid],
        )
        st.session_state["selected_paper_id"] = selected_id

        try:
            processed_data = storage.load_processed_paper_dict(selected_id)
            analysis_obj = storage.load_analysis(selected_id)
        except Exception as exc:
            st.error(f"Failed to load paper '{selected_id}': {exc}")
            st.stop()

        paper_name = storage.load_paper_name(selected_id)
        has_analysis = analysis_obj is not None
        section_titles = [
            section.get("title", "Untitled")
            for section in processed_data.get("sections", [])
        ]

        st.caption(
            f"Pages: {processed_data.get('page_count')} | "
            f"Characters: {processed_data.get('total_characters')} | "
            f"Sections: {len(section_titles)}"
        )

        can_run = has_analysis and has_key
        analyze_label = "Re-run Analysis" if has_analysis else "Analyze Paper"
        if st.button(analyze_label, type="primary", use_container_width=True, disabled=not has_key):
            with st.spinner("Running Paper Analyzer agent..."):
                try:
                    processed_path = storage.processed_paper_path(selected_id)
                    result = _run_async(paper_analysis.analyze_paper(processed_path))
                    storage.save_analysis(selected_id, result)
                    st.success("Analysis completed.")
                    st.rerun()
                except Exception as exc:
                    _handle_agent_error(exc)

    # Main area tabs
    tab_overview, tab_prof, tab_res, tab_math, tab_review, tab_quiz, tab_doubt, tab_chat = st.tabs(
        [
            "Overview",
            "Professor",
            "Researcher",
            "Math & Diagram",
            "Critical Review",
            "Quiz",
            "Doubt Solver",
            "Chat",
        ]
    )

    with tab_overview:
        if analysis_obj is not None:
            render_analysis(analysis_obj.model_dump())
        else:
            st.warning(
                "This paper has not been analyzed yet. Click **Analyze Paper** in the sidebar."
            )
        if section_titles:
            with st.expander("Extracted Sections"):
                for title in section_titles:
                    st.markdown(f"- {title}")

    def render_text_agent_tab(
        tab: Any,
        key: str,
        button_label: str,
        coro_factory: Any,
    ) -> None:
        with tab:
            state_key = f"{selected_id}_{key}"
            if st.button(button_label, key=f"btn_{state_key}", disabled=not can_run):
                with st.spinner("Generating response..."):
                    try:
                        analysis_path = storage.analysis_path(selected_id)
                        st.session_state[state_key] = _run_async(coro_factory(analysis_path))
                    except Exception as exc:
                        _handle_agent_error(exc)
            if state_key in st.session_state:
                st.markdown(st.session_state[state_key])
            elif not has_analysis:
                st.info("Run **Analyze Paper** first to enable this agent.")

    render_text_agent_tab(
        tab_prof,
        "professor",
        "Generate Beginner Explanation",
        lambda path: professor_explanation.explain_paper(
            path, paper_id=selected_id, paper_name=paper_name
        ),
    )
    render_text_agent_tab(
        tab_res,
        "researcher",
        "Generate Technical Explanation",
        lambda path: researcher_explanation.explain_paper(
            path, paper_id=selected_id, paper_name=paper_name
        ),
    )
    render_text_agent_tab(
        tab_math,
        "math",
        "Generate Math & Mermaid Diagram",
        lambda path: math_diagram.explain_math(
            path, paper_id=selected_id, paper_name=paper_name
        ),
    )
    render_text_agent_tab(
        tab_review,
        "review",
        "Generate Critical Review",
        lambda path: critical_review.review_paper(
            path, paper_id=selected_id, paper_name=paper_name
        ),
    )

    with tab_quiz:
        quiz_key = f"{selected_id}_quiz"
        if st.button("Generate Quiz", disabled=not can_run):
            with st.spinner("Generating multiple-choice quiz..."):
                try:
                    analysis_path = storage.analysis_path(selected_id)
                    quiz_obj = _run_async(
                        quiz_workflow.generate_quiz(
                            analysis_path, paper_id=selected_id, paper_name=paper_name
                        )
                    )
                    st.session_state[quiz_key] = quiz_obj.model_dump()
                except Exception as exc:
                    _handle_agent_error(exc)

        quiz_data = st.session_state.get(quiz_key)
        if quiz_data:
            questions = quiz_data.get("questions", [])
            with st.form(f"quiz_form_{selected_id}"):
                user_answers: dict[int, str | None] = {}
                for idx, q in enumerate(questions):
                    st.markdown(f"**Q{idx + 1}. {q['question']}**")
                    user_answers[idx] = st.radio(
                        label=f"Select answer for Q{idx + 1}",
                        options=q["options"],
                        index=None,
                        key=f"q_{selected_id}_{idx}",
                        label_visibility="collapsed",
                    )
                submitted = st.form_submit_button("Check Answers")

            if submitted:
                score = 0
                for idx, q in enumerate(questions):
                    chosen = user_answers[idx]
                    correct = q["correct_answer"]
                    if chosen == correct:
                        score += 1
                        st.success(f"Q{idx + 1}: Correct! {q['explanation']}")
                    else:
                        st.error(
                            f"Q{idx + 1}: Incorrect (selected: {chosen!r}, correct: {correct!r}). "
                            f"{q['explanation']}"
                        )
                st.info(f"Score: {score} / {len(questions)}")
        elif not has_analysis:
            st.info("Run **Analyze Paper** first to generate a quiz.")

    with tab_doubt:
        question = st.text_area("Ask a specific question about the paper")
        if st.button("Ask Doubt Solver", disabled=not can_run):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Thinking..."):
                    try:
                        analysis_path = storage.analysis_path(selected_id)
                        answer = _run_async(
                            doubt_solver.solve_doubt(
                                analysis_path,
                                question.strip(),
                                paper_id=selected_id,
                                paper_name=paper_name,
                            )
                        )
                        st.markdown(answer)
                    except Exception as exc:
                        _handle_agent_error(exc)

    with tab_chat:
        history_key = f"{selected_id}_chat_history"
        st.session_state.setdefault(history_key, [])

        for msg in st.session_state[history_key]:
            with st.chat_message(msg["role"]):
                if msg.get("agent"):
                    st.caption(f"Handled by: {msg['agent']}")
                st.markdown(msg["content"])

        prompt = st.chat_input(
            "Ask anything — the orchestrator will route to the right specialist",
            disabled=not can_run,
        )
        if prompt:
            st.session_state[history_key].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Routing to specialist agent..."):
                    try:
                        analysis_path = storage.analysis_path(selected_id)
                        result = _run_async(
                            orchestrator_workflow.run_orchestrator(
                                analysis_path,
                                prompt,
                                paper_id=selected_id,
                                paper_name=paper_name,
                                session_id=f"{session_dir.name}_{selected_id}",
                                db_path=session_dir / "conversation.db",
                            )
                        )
                        agent_name = result.last_agent.name if result.last_agent else "Unknown"
                        response_text = _format_output(result.final_output)
                        st.caption(f"Handled by: {agent_name}")
                        st.markdown(response_text)
                        st.session_state[history_key].append(
                            {
                                "role": "assistant",
                                "agent": agent_name,
                                "content": response_text,
                            }
                        )
                    except Exception as exc:
                        _handle_agent_error(exc)


if __name__ == "__main__":
    main()
