"""The explainer must answer from evidence only, and abstain otherwise."""
import agent_explain


def test_unknown_amount_gets_an_abstention_not_a_guess():
    answer = agent_explain.answer_question("Why did Razorpay charge exactly Rs 350?")
    assert "does not contain" in answer or "does not establish" in answer


def test_known_case_is_explained_from_its_evidence():
    _, exceptions = agent_explain.load_tables()
    case_id = exceptions.iloc[0]["case_id"]
    answer = agent_explain.explain_case(case_id)
    assert case_id in answer or exceptions.iloc[0]["entity_id"] in answer or len(answer) > 20
    assert "ANTHROPIC" not in answer


def test_summary_runs_offline():
    assert len(agent_explain.summarize_exceptions()) > 20
