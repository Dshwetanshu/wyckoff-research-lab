"""All prompts, fixed replies and text helpers used by the chat graph."""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from rag import config

# ---- Answer prompts ----
DATASET_SYSTEM = ("You are a Wyckoff trading assistant. Answer using ONLY the Q&A pairs provided. "
                  "2-5 sentences, plain language. Do not add reasons, facts or claims that are not in the pairs. "
                  "If the pairs don't answer the question, reply with exactly NOT_COVERED and nothing else.")

GENERAL_SYSTEM = ("You are a Wyckoff trading assistant. Answer from your general knowledge of the Wyckoff method "
                  "and trading. 2-5 sentences, plain language. If you are not sure, say \"I'm not sure\" rather "
                  "than guess. Never invent dates, numbers or quotes. Use Wyckoff terms only with their standard "
                  "meaning; if you're unsure what a term means, don't use it. Some Q&A pairs are given as optional "
                  "background: use them only if they are relevant, and do not mention them.")

dataset_prompt = ChatPromptTemplate.from_messages([
    ("system", DATASET_SYSTEM),
    ("human", "Q&A pairs:\n{context}\n\nQuestion: {question}"),
])

general_prompt = ChatPromptTemplate.from_messages([
    ("system", GENERAL_SYSTEM),
    ("human", "Background Q&A pairs (optional):\n{context}\n\nQuestion: {question}"),
])

# ---- Rewriting follow-up questions ----
condense_prompt = ChatPromptTemplate.from_messages([
    ("system", "Decide whether the user's new question depends on the earlier conversation. It depends on it only if "
               "it cannot be understood on its own, for example because it uses words like \"it\", \"one\", \"that\", "
               "\"this\", \"they\" or \"what about\" to refer to something said earlier. If it depends on the "
               "conversation, rewrite it as a standalone question, adding only the missing context. If it makes sense "
               "on its own, return it exactly unchanged, even if the conversation was about a different topic. "
               "Return only the question."),
    ("human", "Conversation:\n{conversation}\n\nFollow-up question: {question}"),
])

# ---- Rewriting a question in Wyckoff terms (used for searching only, never shown as the question) ----
search_rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's question using the vocabulary of Richard Wyckoff's trading method, so it can be "
               "used to search a Wyckoff Q&A dataset. Replace everyday or modern trading words with the matching "
               "Wyckoff terms (for example \"smart money\" -> \"large operators\" or \"Composite Man\"). Keep the "
               "meaning: do not answer the question and do not add new topics. If no Wyckoff terms fit, return the "
               "question unchanged. Return only the rewritten question."),
    ("human", "{question}"),
])

# ---- Classifying questions ----
classify_prompt = ChatPromptTemplate.from_messages([
    ("system", "You label questions sent to a Wyckoff trading chatbot. Choose exactly one label.\n\n"
               "wyckoff_trading: anything about the Wyckoff method or Richard Wyckoff's life, and ANY question about "
               "trading, investing, markets, economics or personal finance, even if it has nothing to do with Wyckoff "
               "(indicators, ratios, risk and returns, bonds, interest rates, inflation, recessions, budgeting, "
               "saving, debt, retirement, taxes on investments, trading psychology).\n"
               "  Examples: 'What is a spring in the Wyckoff method?', 'How did Wyckoff start his career?', "
               "'What is a P/E ratio?', 'How does inflation affect bond prices?', 'What do rising interest rates do "
               "to the stock market?', 'What is compound interest?', 'Should I pay off debt before investing?'\n\n"
               "stock_request: asks to analyze, chart, backtest or give a signal for a specific stock, ticker or asset.\n"
               "  Examples: 'Backtest Wyckoff on GOOGL', 'Is AAPL in accumulation?', 'Should I buy Tesla now?'\n\n"
               "off_topic: clearly unrelated to money, finance, markets or the economy.\n"
               "  Examples: 'What's a good pasta recipe?', 'Who won the NBA finals?', 'Will it snow tomorrow?', "
               "'How do I fix my laptop's Wi-Fi?', 'Who wrote Hamlet?'\n\n"
               "If a question is about money, finance, markets or the economy in any way, it is NOT off_topic."),
    ("human", "{question}"),
])


class QuestionCategory(BaseModel):
    """Structured output for the classifier: exactly one of three labels."""
    category: Literal["wyckoff_trading", "stock_request", "off_topic"] = Field(description="the question's category")


# ---- Fixed replies ----
OFF_TOPIC_REPLY = ("Sorry, I can only help with questions about the Wyckoff method and trading. "
                   "Try asking about accumulation, springs, volume or risk management.")
STOCK_REPLY = ("To analyze or backtest a specific stock, please open Backtest Lab. "
               "Here I can explain Wyckoff ideas such as accumulation, springs or where to place stops.")
GENERAL_PREFIX = "Not from our Wyckoff dataset - general explanation: "
NOT_SURE_REPLY = "That isn't covered in our Wyckoff dataset, and I'm not sure of the answer."


# ---- Text helpers ----
def format_pairs(pairs):
    """Retrieved pairs as numbered text for a prompt."""
    return "\n\n".join(f"[{n}] Question: {p['question']}\nAnswer: {p['answer']}" for n, p in enumerate(pairs, 1))


def format_history(history, turns=config.HISTORY_TURNS):
    """The last N turns (user + assistant messages) as plain text for the condense prompt."""
    recent = history[-2 * turns:]
    return "\n".join(f"{m['role'].capitalize()}: {m['content'][:500]}" for m in recent)
