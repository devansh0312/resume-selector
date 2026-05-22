import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def load_a2a_messages(thread_id: str | None = None) -> tuple[list[dict], str | None]:
    params = {"limit": 50}
    if thread_id:
        params["thread_id"] = thread_id
    response = requests.get(f"{API_BASE_URL}/a2a/messages", params=params, timeout=30)
    if response.status_code >= 400:
        return [], response.text
    return response.json().get("messages", []), None


def refresh_a2a_messages(thread_id: str | None = None) -> None:
    messages, error = load_a2a_messages(thread_id)
    st.session_state["a2a_messages"] = messages
    st.session_state["a2a_error"] = error

st.set_page_config(page_title="Hiring Intelligence", layout="wide")
st.title("Hiring Intelligence")

search_tab, analytics_tab, collaboration_tab = st.tabs(["Screening", "Analytics", "Collaboration"])

with st.sidebar:
    st.header("Filters")
    min_experience = st.slider("Minimum experience", 0, 20, 2)
    role_category = st.selectbox(
        "Role category",
        ["", "Data/AI", "Backend Engineering", "Frontend Engineering", "Cloud/DevOps", "General Technology"],
    )
    education = st.text_input("Education contains")
    limit = st.slider("Candidates", 3, 25, 10)
    fast_mode = st.checkbox("Fast mode", value=True, help="Skip cross-encoder reranking and LLM agents for faster results.")
    require_specific = st.checkbox("Ask if job prompt is vague", value=True)

with analytics_tab:
    st.subheader("Hiring analytics")
    if st.button("Refresh analytics"):
        analytics_response = requests.get(f"{API_BASE_URL}/analytics", timeout=30)
        if analytics_response.status_code >= 400:
            st.error(analytics_response.text)
        else:
            analytics = analytics_response.json()
            c1, c2, c3 = st.columns(3)
            c1.metric("Candidates", analytics.get("candidate_count", 0))
            c2.metric("Feedback events", analytics.get("feedback_count", 0))
            c3.metric("Job searches", analytics.get("query_count", 0))

            top_skills = pd.DataFrame(analytics.get("top_skills", []), columns=["skill", "count"])
            selected_skills = pd.DataFrame(analytics.get("selected_candidate_skills", []), columns=["skill", "count"])
            role_distribution = pd.DataFrame(analytics.get("role_distribution", []), columns=["role_category", "count"])
            exp_buckets = pd.DataFrame(
                [{"bucket": key, "count": value} for key, value in analytics.get("experience_buckets", {}).items()]
            )

            if not top_skills.empty:
                st.plotly_chart(px.bar(top_skills, x="skill", y="count", title="Skill supply in candidate pool"), use_container_width=True)
            if not selected_skills.empty:
                st.plotly_chart(px.bar(selected_skills, x="skill", y="count", title="Skills in candidates selected for interview"), use_container_width=True)
            if not role_distribution.empty:
                st.plotly_chart(px.pie(role_distribution, names="role_category", values="count", title="Role distribution"), use_container_width=True)
            if not exp_buckets.empty:
                st.plotly_chart(px.bar(exp_buckets, x="bucket", y="count", title="Experience distribution"), use_container_width=True)

with collaboration_tab:
    st.subheader("Agent-to-agent messages")
    thread_filter = st.text_input(
        "Thread ID",
        placeholder="candidate-123 or leave blank",
        key="collaboration_thread_filter",
    )
    if "a2a_messages" not in st.session_state:
        refresh_a2a_messages()
    if st.button("Load messages"):
        refresh_a2a_messages(thread_filter.strip() or None)
    if st.session_state.get("a2a_error"):
        st.error(st.session_state["a2a_error"])
    elif not st.session_state.get("a2a_messages"):
        st.info("No messages found.")
    else:
        for message in st.session_state["a2a_messages"]:
            st.markdown(f"**{message['sender_role']} -> {message['recipient_role']}**")
            st.write(message["message"])
            st.caption(f"Thread: {message['thread_id']} | Candidate: {message.get('candidate_id') or '-'} | {message['created_at']}")

with search_tab:
    job_description = st.text_area("Job description", height=220, placeholder="Paste the recruiter job description here...")
    run = st.button("Rank candidates", type="primary")

if "run" in locals() and run:
    if len(job_description.strip()) < 20:
        st.error("Please enter a fuller job description.")
        st.stop()
    filters = {"min_experience": min_experience}
    if role_category:
        filters["role_category"] = role_category
    if education:
        filters["education"] = education
    payload = {
        "job_description": job_description,
        "filters": filters,
        "limit": limit,
        "fast_mode": fast_mode,
        "require_specific": require_specific,
    }
    with st.spinner("Retrieving, reranking, and evaluating candidates..."):
        response = requests.post(f"{API_BASE_URL}/rank_candidates", json=payload, timeout=180)
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", {})
        except ValueError:
            detail = response.text
        if isinstance(detail, dict) and (
            detail.get("protected_attribute_hits") or detail.get("language_warnings")
        ):
            st.error(detail.get("message", "This job description may contain biased or protected-attribute criteria."))
            if detail.get("protected_attribute_hits"):
                st.write("Protected-attribute risk:", ", ".join(detail["protected_attribute_hits"]))
            if detail.get("language_warnings"):
                st.write("Problematic language:", ", ".join(detail["language_warnings"]))
            st.info(detail.get("recommendation", "Use only job-relevant skills, experience, and responsibilities."))
        elif isinstance(detail, dict) and detail.get("clarifying_questions"):
            st.warning(detail.get("message", "Please add more detail to the job description."))
            st.write(f"Specificity score: {detail.get('score', 0)}/100")
            st.markdown("**Questions to answer:**")
            for question in detail["clarifying_questions"]:
                st.write(f"- {question}")
        else:
            st.error(detail)
        st.stop()
    results = response.json()
    if not results:
        st.info("No matching candidates found.")
        st.stop()

    df = pd.DataFrame(results)
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Rankings")
        st.dataframe(
            df[["candidate_id", "final_score", "retrieval_score", "rerank_score"]],
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.subheader("Score distribution")
        st.plotly_chart(px.bar(df, x="candidate_id", y="final_score"), use_container_width=True)

    st.subheader("Candidate explanations")
    for item in results:
        with st.expander(f"{item['candidate_id']} · {item.get('final_score', 0):.1f}"):
            st.write(item.get("explanation"))
            cols = st.columns(3)
            cols[0].markdown("**Strengths**")
            cols[0].write(", ".join(item.get("strengths") or ["None captured"]))
            cols[1].markdown("**Missing skills**")
            cols[1].write(", ".join(item.get("missing_skills") or ["None captured"]))
            cols[2].markdown("**Transferable skills**")
            cols[2].write(", ".join(item.get("transferable_skills") or ["None captured"]))
            emotion_eval = (item.get("agent_details") or {}).get("emotion_eval") or {}
            if emotion_eval:
                st.markdown("**Resume emotional tone**")
                e1, e2, e3 = st.columns(3)
                e1.metric("Tone", emotion_eval.get("tone", "neutral"))
                e2.metric("Confidence", emotion_eval.get("confidence_score", 0))
                e3.metric("Style", emotion_eval.get("communication_style", "descriptive"))
                st.write(emotion_eval.get("summary", "No tone summary available."))
                if emotion_eval.get("risk_signals"):
                    st.caption("Cautious wording signals: " + ", ".join(emotion_eval["risk_signals"]))

            with st.form(f"feedback-{item['candidate_id']}"):
                rating = st.slider("Recruiter rating", 1, 5, 3, key=f"rating-{item['candidate_id']}")
                selected = st.checkbox("Selected for interview", key=f"selected-{item['candidate_id']}")
                notes = st.text_area("Notes", key=f"notes-{item['candidate_id']}")
                submitted = st.form_submit_button("Submit feedback")
                if submitted:
                    requests.post(
                        f"{API_BASE_URL}/feedback",
                        json={
                            "candidate_id": item["candidate_id"],
                            "rating": rating,
                            "notes": notes,
                            "selected_for_interview": selected,
                        },
                        timeout=30,
                    )
                    st.success("Feedback recorded.")

            with st.form(f"handoff-{item['candidate_id']}"):
                st.markdown("**Interview handoff**")
                recruiter_id = st.text_input("Recruiter ID", key=f"recruiter-{item['candidate_id']}")
                hiring_manager_id = st.text_input("Hiring manager ID", key=f"hm-{item['candidate_id']}")
                suggested_times = st.text_area(
                    "Suggested times, one per line",
                    key=f"times-{item['candidate_id']}",
                    placeholder="2026-05-22 10:00\n2026-05-22 15:00",
                )
                handoff_notes = st.text_area("Handoff notes", key=f"handoff-notes-{item['candidate_id']}")
                handoff_submitted = st.form_submit_button("Send to scheduling agent")
                if handoff_submitted:
                    response = requests.post(
                        f"{API_BASE_URL}/handoff_interview",
                        json={
                            "candidate_id": item["candidate_id"],
                            "recruiter_id": recruiter_id,
                            "hiring_manager_id": hiring_manager_id,
                            "suggested_times": [line.strip() for line in suggested_times.splitlines() if line.strip()],
                            "notes": handoff_notes,
                        },
                        timeout=30,
                    )
                    if response.status_code >= 400:
                        st.error(response.text)
                    else:
                        thread_id = response.json().get("thread_id")
                        st.session_state["a2a_active_thread"] = thread_id
                        refresh_a2a_messages(thread_id)
                        st.success(f"Interview handoff created in thread {thread_id}.")

            with st.form(f"a2a-{item['candidate_id']}"):
                st.markdown("**Message hiring manager agent**")
                a2a_message = st.text_area(
                    "Message",
                    key=f"a2a-message-{item['candidate_id']}",
                    placeholder="Please review this candidate for the backend platform role.",
                )
                a2a_submitted = st.form_submit_button("Send A2A message")
                if a2a_submitted:
                    response = requests.post(
                        f"{API_BASE_URL}/a2a/messages",
                        json={
                            "thread_id": f"candidate-{item['candidate_id']}",
                            "sender_role": "recruiter_agent",
                            "recipient_role": "hiring_manager_agent",
                            "candidate_id": item["candidate_id"],
                            "message": a2a_message,
                            "metadata": {"final_score": item.get("final_score")},
                        },
                        timeout=30,
                    )
                    if response.status_code >= 400:
                        st.error(response.text)
                    else:
                        thread_id = f"candidate-{item['candidate_id']}"
                        st.session_state["a2a_active_thread"] = thread_id
                        refresh_a2a_messages(thread_id)
                        st.success("Message sent.")
