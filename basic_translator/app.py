from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import logging
logging.basicConfig(level=logging.INFO)


load_dotenv()

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama3-70b-8192")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful translation assistant. Translate the following text to {language} language."),
    ("user", "{text}")
])

parser = StrOutputParser()
chain = prompt | llm | parser

@app.route('/')
def index():
    return render_template('translate.html')

@app.route('/translate', methods=['POST'])
def translate():
    data = request.get_json()
    text = data.get('text')
    language = data.get('language')
    app.logger.info(f"Received text: {text!r}, language: {language!r}")
    print(f"Received text: {text!r}, language: {language!r}", flush=True)
    if not text or not language:
        return jsonify({"error": "Missing 'text' or 'language' in request"}), 400

    try:
        result = chain.invoke({"text": text, "language": language})
        return jsonify({"translation": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=True)