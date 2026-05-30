import os
import logging
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY is not set. Please copy .env.example to .env and add your key."
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

logger.info("Indexing hotel guide document — this may take a few seconds …")
from loader import retrieve  # noqa: E402  (intentional late import after env setup)
logger.info("Document indexed and vector store ready.")

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
    api_key=GEMINI_API_KEY,
)

SYSTEM_PROMPT = (
    "You are a professional and welcoming hotel concierge assistant for Grandview "
    "Pinnacle Hotel. Use the provided context to answer the guest's questions to the "
    "best of your ability. If the guest greets you, or asks a general question about "
    "the hotel, provide a warm and helpful response based on the context. If the "
    "guest's specific question cannot be answered using the context, politely say: "
    "'I am sorry, I do not have that information. Please contact the front desk by "
    "dialing 0.' Do not make up any factual information that is not in the context."
)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True, silent=True) or {}
        user_message = (data.get("message") or "").strip()

        if not user_message:
            return jsonify({"error": "Missing or blank 'message' field."}), 400

        logger.info("User: %s", user_message)

        try:
            chunks = retrieve(user_message, k=4)
        except Exception as exc:
            logger.exception("Retrieval failed: %s", exc)
            return jsonify({"error": "We are having trouble accessing hotel information. Please try again."}), 500

        context = "\n".join(chunks)

        messages = [SystemMessage(content=f"{SYSTEM_PROMPT}\n\nContext:\n{context}")]

        history = data.get("history", [])
        for item in history:
            role = item.get("role", "")
            content = item.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "bot":
                messages.append(AIMessage(content=content))

        messages.append(HumanMessage(content=user_message))

        try:
            response = llm.invoke(messages)
            reply_text = response.content
        except Exception as exc:
            logger.exception("LLM call failed: %s", exc)
            return jsonify({"error": "I am unable to process your request right now. Please try again shortly."}), 500

        logger.info("Bot: %s", reply_text[:120])
        return jsonify({"reply": reply_text})

    except Exception as exc:
        logger.exception("Unexpected error in /chat: %s", exc)
        return jsonify({"error": "An unexpected error occurred. Please try again."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
