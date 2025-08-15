# MediBot: Your AI Health Assistant 🤖

MediBot is an advanced, multi-functional chatbot designed to serve as an AI-powered health assistant. Built with Python, Streamlit, and the LangChain framework, it leverages a powerful agentic core to understand user intent and utilize a suite of specialized tools to provide accurate and relevant information.

---

## ✨ Features

### 🧠 Intelligent Multi-Workflow Agent

At its core, MediBot uses a LangChain agent powered by **Llama 3** that can intelligently decide which tool to use based on the user's query, including whether an image has been provided.

### 💊 Prescription & Medicine Analysis

- **Image Upload:** Users can upload images of prescriptions or medicine packages.
- **Local OCR:** Utilizes the free and open-source `easyocr` library to perform Optical Character Recognition locally, ensuring privacy and no API costs.
- **Intelligent Text Filtering:** The raw OCR output is processed by an LLM to accurately identify only the medicine names and dosages.

### 📂 Dedicated Drug Database

- MediBot queries a local **SQLite database (**``**\*\*\*\*)** for detailed, structured, and reliable information on medicine descriptions, side effects, and more.
- A specialized **SQL Agent** translates natural language queries into precise SQL for accurate lookups.

### 📚 General Medical Q&A (RAG)

- For general questions about medical conditions, symptoms, and definitions, MediBot uses a **Retrieval-Augmented Generation (RAG)** pipeline.
- Queries a local **FAISS vector store (**``**\*\*\*\*)** to provide answers from a trusted knowledge base.
- **Web Search Fallback:** If the local knowledge base doesn’t have the answer, the agent can use **Tavily Search** to fetch the most current information from the web.

### 🔬 Transparent Thought Process

The user interface displays the agent's real-time "thought process" as it decides which tools to use and analyzes results, building trust with users.

---

## 🛠️ Architecture Overview

- **Frontend:** Streamlit for a fast, interactive web interface
- **Backend/Orchestration:** LangChain to create and manage the intelligent agent and its tools
- **LLM Engine:** Groq API for high-speed Llama 3 inference

**Tools Used:**

- OCR: `easyocr` (Local)
- Drug Info: `langchain_community.agent_toolkits.create_sql_agent` (Local SQLite DB)
- General Info: `RetrievalQA` with a FAISS vector store (Local)
- Web Search: TavilySearch (API)

---

## 🚀 Setup and Installation

### Prerequisites

- Python 3.9+
- Git

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
# On macOS/Linux
source venv/bin/activate
# On Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Data, Databases, and Models

#### Drug Database (`drugs.db`)

1. Place your drug database CSV file (e.g., `drug_database.csv`) in the root directory.
2. Run the provided script to generate the SQLite database:

```bash
python convert_to_sqlite.py
```

#### RAG Vector Store (`vectorstore/db_faiss`)

Ensure your FAISS vector store, created from your medical encyclopedia documents, is located in the `vectorstore/db_faiss` directory.

#### EasyOCR Models (`easyocr_models/`)

1. Create a folder named `easyocr_models` in your project root.
2. Run the `create_prescription_reader_tool` function locally once. EasyOCR will download model files to a hidden cache.
3. Copy these model files into the `easyocr_models` folder to make the project self-contained.

### 5. Configure Environment Variables

Create a `.env` file in the root directory and add your API keys:

```env
GROQ_API_KEY="gsk_YourGroqApiKey"
```

---

## ▶️ How to Run

```bash
streamlit run your_main_script_name.py
```

Open your web browser and navigate to the local URL provided (usually `http://localhost:8501`).

---

## 📁 Project Structure

```
.
├── your_main_script_name.py    # Main Streamlit application script
├── convert_to_sqlite.py        # Utility script to create the drug DB
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (API keys)
├── drugs.db                    # SQLite database for medicine info
├
└── /vectorstore/               # Directory for RAG knowledge base
    └── /db_faiss/
        ├── index.faiss
        └── index.pkl
```

---

## 💡 Notes

- Ensure all local files (databases, OCR models, vector stores) are correctly placed before running.
- The agent combines local knowledge with web search for best results.

