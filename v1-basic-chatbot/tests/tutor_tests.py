import pytest


class TestStudyBudyyV5:
    def test_tutor_explains_concept(self):
        """Tutor should search and explain"""
        explanation = tutor_explain(
            tutor_llm,
            query="Explain RAG",
            context=search_materials("RAG")
        )

        assert "retrieval" in explanation.lower()
        assert len(explanation) > 100

    def test_card_generator_produces_valid_json(self):
        """Card generator should output parseable cards."""
        cards = generate_cards(
            card_generator_llm,
            topic="embeddings",
            context=search_materials("embeddings")
        )

        assert len(cards) > 0
        assert all("question" in c for c in cards)
        assert all("answer" in c for c in cards)

    def test_quality_checker_rejects_bad_cards(self):
        """Quality checker should catch problems."""
        bad_card = {
            "question": "What?",  # Too vague
            "answer": "Yes",      # Not helpful
            "topic": "Unknown"
        }

        approved = check_cards_batch(quality_checker_llm, [bad_card])
        # Either rejected or revised
        assert len(approved) == 0 or approved[0]["question"] != "What?"

    def test_full_learning_workflow(self):
        """Complete workflow: question -> explanation -> cards."""
        state = {
            "query": "Teach me about vector databases",
            "messages": [],
            "current_mode": "learning",
            "pending_cards": [],
            "approved_cards": [],
            "current_topic": "",
            "card_context": None,
            "response": "",
            "next_agent": None,
        }

        result = studybuddy.invoke(state)

        # Should have a response
        assert result.get("response")
        assert len(result["response"]) > 100
