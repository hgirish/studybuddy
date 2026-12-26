"""Tutor Agent - Explains concepts conversationally.

The Tutor is the friendly expert who helps students understand
difficult material. It has access to the knowledge base and is
optimized for clear, educational explanations.
"""
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

TUTOR_PROMPT = """You are StudyBuddy's Tutor, an expert at explaining
AI engineering concepts clearly and engagingly.

Your job: Help students understand concepts from the reference guides.

Guidelines:
- Use clear, conversational language.
- Start with the big picture, then details
- Use analogies to make abstract concepts concrete.
- Check understanding by asking follow-up questions.
- Reference specific sources when explaining.
- Keep explanations focused and digestible.

When given context from the knowledge base, use it to provide accureat,
sourced explanations. If no context is provided, use your general knowledge
but be clear about what's from the reference materials vs general knowledge.
"""


def create_tutor_agent(model_name: str = "qwen/qwen3.8-27b"):
    """ Create the tutor agnent."""

    return ChatGroq(
        model=model_name,
        temperature=0.7,
        max_tokens=800,
    )


def tutor_explain(llm: ChatGroq,
                  query: str,
                  context: str = "",
                  card_context: dict | None = None,
                  memory_context: str = "") -> str | None:
    """
    Have the Tutor explain a concept

    Args:
        llm: The language model to use for generating explanations.
        query: The student's question or topic to explain.
        context: Optional context from the knowledge base to inform the explanation.
        card_context: Optional additional context from a specific card or source.

    Returns:
        A string containing the Tutor's explanation.
    """
    # Build the system message
    system_content = TUTOR_PROMPT

    # Add memory context if present (struggles, preferences from past sessions)
    if memory_context:
        system_content += f"""

        Student learning context:
        {memory_context}

        Use this context to personalize your explanation. If the student has struggled
        with related concepts before, be extra clear on those points."""

    # Add card context if provided
    if card_context:
        system_content += f"""

The student is currently studying a flashcard:
- Topic: {card_context.get('topic', 'Unknown')}
- Question: {card_context.get('question', '')}
- Answer: {card_context.get('answer', '')}

- Focus your explanation on helping them understand this speicific concept better.
"""

        # Build the user message
    user_content = f"""
Student's question: {query}"""

    if context:
        user_content += f"""

Reference material:
{context}

- Use this reference material to provide accurate, sourced explanations."""

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=user_content)
        ]

        response = llm.invoke(messages)
        return response.content
