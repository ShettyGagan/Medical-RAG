import os
import asyncio
import sys
import warnings
import streamlit as st
import easyocr

from langchain.agents import Tool,create_tool_calling_agent,AgentExecutor
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate,MessagesPlaceholder
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain.memory import ConversationBufferMemory
from langchain_tavily import TavilySearch

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

# Fix for asyncio on Windows
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Suppress HuggingFace deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

DB_FAISS_PATH = "vectorstore/db_faiss"

@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db

@st.cache_resource
def load_llm(model,api_key):
    llm=ChatGroq(
        groq_api_key=api_key,
        model_name=model,
        temperature=0.5,
        max_tokens=512
    )
    return llm

@st.cache_resource
def create_drug_sql_tool():
    if not os.path.exists("drugs.db"): return None
    try:
        db = SQLDatabase.from_uri("sqlite:///drugs.db")
        llm_sql = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

        SQL_AGENT_PROMPT_TEMPLATE = """
        You are an expert SQLite agent. Your goal is to create and execute queries to answer a user's question about a medicine.

        You have access to a table named `medicines`.
        The columns in this table are: `sub_category`, `product_name`, `salt_composition`, `product_price`, `product_manufactured`, `medicine_desc`, `side_effects`, `drug_interactions`.

        Follow these rules strictly:
        1.  When searching for a medicine, always query the `product_name` column.
        2.  To handle variations in medicine names (like dosages or brand extensions), you MUST use the `LIKE` operator with wildcards (`%`). For example, if the user asks for 'Forxiga 10mg', your WHERE clause should be `WHERE product_name LIKE '%Forxiga%'`.
        3.  To provide a complete answer, always select all columns from the table using `SELECT *`.
        4.  If your query returns multiple rows, strictly return the information for the first one or two rows.
        5.  Never invent or guess column names. Use only the columns listed above.
        """

        sqlprompt = ChatPromptTemplate.from_messages([
            ("system", SQL_AGENT_PROMPT_TEMPLATE),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        sql_agent = create_sql_agent(llm=llm_sql, db=db, agent_type="openai-tools",prompt=sqlprompt, verbose=True)
        return Tool(
            name="Drug_Database_Tool",
            func=sql_agent.invoke,
            description="Use this tool to get detailed information about a specific medicine from a trusted database. The input must be the name of the medicine."
        )
    except Exception as e:
        print(f"Error creating SQL tool: {e}")
        return None
    

def create_prescription_reader_tool(llm): 
    """Creates a tool for reading medicine names from an image using local OCR."""
    
    # Initialize the OCR reader
    reader = easyocr.Reader(['en']) 
    
    def analyze_prescription_with_local_ocr(query: str) -> str:
        """
        Analyzes an uploaded image by performing local OCR and then sending the
        extracted text to an LLM to identify medicine names.
        """
        if not st.session_state.get("image_data"):
            return "No image has been uploaded. Ask the user to upload one."

        try:
            image_bytes = st.session_state.image_data
            
            # --- Step 1: Extract all text using EasyOCR ---
            # The 'detail=0' argument returns a simple list of text strings.
            raw_text_list = reader.readtext(image_bytes, detail=0)
            
            if not raw_text_list:
                return "OCR could not detect any text in the image."

            raw_text = "\n".join(raw_text_list)
            
            # --- Step 2: Filter the text with your main LLM (Llama 3) ---
            filter_prompt = f"""
            You are an expert pharmacist. The following is a list of raw text extracted from a prescription image using OCR:
            ---
            {raw_text}
            ---
            Your task is to analyze this messy text and identify ONLY the medicine names and their corresponding dosages.
            - Ignore all other text like doctor's names, addresses, dates, or irrelevant words.
            - Return the result as a clean, comma-separated list. For example: 'Paracetamol 500mg, Amoxicillin 250mg'.
            - If you cannot identify any plausible medicine names from the text, return 'No medicine names could be identified'.
            """
            
            # Use the main LLM to understand the OCR'd text
            response = llm.invoke(filter_prompt)
            return response.content

        except Exception as e:
            return f"An error occurred during prescription analysis: {str(e)}"

    return Tool(
        name="Prescription_Reader_Tool",
        func=analyze_prescription_with_local_ocr,
        description="Use this tool FIRST when a user uploads an image of a prescription or medicine box and asks to identify the medicines. It uses local OCR to extract text and an LLM to find the medicine names."
    )
    

def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt


def main():
    st.title("Ask MediBot 🤖")

    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'memory' not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    if "image_data" not in st.session_state:
        st.session_state.image_data=None

    #sidebar
    with st.sidebar:
        st.header("Upload Prescription")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
        if uploaded_file:
            st.session_state.image_data = uploaded_file.getvalue()
            st.image(st.session_state.image_data, caption="Image ready for analysis.")

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input("Ask a question...")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})

        cleaned_prompt=prompt.strip().lower()
        greetings = ["hello", "hi", "hai", "hey", "yo", "greetings"]
        farewells = ["bye", "goodbye", "see you", "farewell", "take care"]
        bot_identity_questions = [
            "who are you", "what are you","what can you do","what is your purpose","who made you","who created you"
            ]

        bot_response=None

        if cleaned_prompt in greetings:
            bot_response = "Hello! I'm MediBot. How can I help you with your medical questions today?"
        elif cleaned_prompt in farewells:
            bot_response = "Goodbye! Stay healthy."
        elif cleaned_prompt in bot_identity_questions:
            bot_response="I am MediBot, a research assistant. I can answer questions on medical topics by searching my knowledge base and the web."
        if bot_response:
            with st.chat_message('bot'):
                st.markdown(bot_response)
            st.session_state.messages.append({'role': 'bot', 'content': bot_response})

        else:

            GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
            groq_model_name = "llama3-70b-8192"
            
            try:

                vectorstore = get_vectorstore()
                llm = load_llm(groq_model_name, GROQ_API_KEY)

                tools = []
                # Prescription/Drug Workflow Tools
                prescription_tool = create_prescription_reader_tool(llm)
                sql_tool = create_drug_sql_tool()
                if prescription_tool: tools.append(prescription_tool)
                if sql_tool: tools.append(sql_tool)

                # --- Tool 1: RAG Tool 
                custom_prompt_template = """
                Use the pieces of information provided in the context to answer user's question.
                If you dont know the answer, just say that you dont know, dont try to make up an answer. 
                Dont provide anything out of the given context

                Context: {context}
                Question: {question}

                Start the answer directly. No small talk please.
                """

                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=vectorstore.as_retriever(search_kwargs={'k': 3}),
                    chain_type_kwargs={'prompt': set_custom_prompt(custom_prompt_template)}
                )

                retrieval_tool = Tool(
                    name="Medical_Encyclopedia",
                    func=lambda q: qa_chain.invoke({"query": q})["result"],
                    description="Use this tool FIRST for any questions about medical definitions, symptoms, causes, and treatments. It is a trusted knowledge base.",
                    
                )
                tools.append(retrieval_tool)

                tavily_search=TavilySearch(max_results=5)
                search_tool = Tool(
                    name="TavilySearch",
                    func=tavily_search.invoke,
                    description="Use this tool ONLY if Medical_Encyclopedia says it does not have information. Use for recent medical news or topics not in the encyclopedia.",
                )

                tools.append(search_tool)
                
                

                # --- Agent and Executor (Correctly defined) ---
                agent_prompt = ChatPromptTemplate.from_messages([
                ("system", """
                You are a highly advanced, multi-talented medical assistant. Your primary goal is to determine the user's intent and select the correct workflow.

                **Reasoning Process:**

                1.  **First, check if the user's input contains the note `[An image has been uploaded...]`.**

                2.  **IF THE IMAGE NOTE IS PRESENT:** You must then evaluate the user's actual text query.
                    -   If the query is about analyzing the image (e.g., "what is this?", "identify this medicine", "read my prescription"), then you MUST use the **`Prescription_Reader_Tool`**.
                    -   If the query is a general medical question NOT related to the image (e.g., "what are the symptoms of the flu?", "tell me about hypertension"), then you MUST **IGNORE THE IMAGE** and proceed to **Workflow 2**.

                3.  **IF THE IMAGE NOTE IS NOT PRESENT:** Decide between the remaining workflows based on the query.

                **Workflows:**

                * **Workflow 1: Prescription & Medicine Analysis**
                    * Triggered by an image-related query OR a text query about a specific medicine name.
                    * **Tools to use:** `Prescription_Reader_Tool` (only for images), followed by `Drug_Database_Tool`.

                * **Workflow 2: General Medical Questions**
                    * Triggered by all other medical questions (e.g., 'what is hypertension?', 'causes of fever').
                    * **Tools to use:** `Medical_Encyclopedia` first, then `TavilySearch` as a fallback.

                Always provide a safety disclaimer for medical answers.
                """),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad")
            ])
                agent = create_tool_calling_agent(llm, tools, agent_prompt)
                
                agent_executor = AgentExecutor(
                    agent=agent,
                    tools=tools,
                    memory=st.session_state.memory,
                    verbose=True,
                    handle_parsing_errors=True,
                    
                )

                agent_input = prompt
                if st.session_state.get("image_data"):
                    agent_input = f"[An image has been uploaded by the user. Please analyze it based on the query below.]\n\nUser Query: {prompt}"
                

                with st.spinner("Thinking..."):
                    response = agent_executor.invoke({"input":agent_input })
                    result_to_show = response["output"]

                st.chat_message('bot').markdown(result_to_show)
                st.session_state.messages.append({'role': 'bot', 'content': result_to_show})

            except Exception as e:
                st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()

