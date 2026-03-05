import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import time
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from huggingface_hub import InferenceClient
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# ⚙️ SYSTEM CONFIGURATION & MODELS
# ==========================================
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
client = InferenceClient(model="meta-llama/Meta-Llama-3-8B-Instruct", token=HF_TOKEN)

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = load_embedding_model()

# ==========================================
# 🧠 CORE FUNCTIONS 
# ==========================================
def classification_pipeline(text):
    patterns = {
        "Final Ruling": r"\b(held|ordered|decree|judgment|dismissed|allowed|hereby)\b",
        "Argument": r"\b(submitted|contended|averred|counsel|petitioner|respondent)\b",
        "Statute": r"\b(section|article|clause|act|schedule|constitution)\b"
    }
    for role, pattern in patterns.items():
        if re.search(pattern, text.lower()): return role
    return "Fact / Background"

def run_real_accuracy_test(chunks, retriever):
    """Real 100-point test with rate-limit protection."""
    sample_size = min(100, len(chunks))
    test_set = chunks[:sample_size]
    hits = 0
    
    progress = st.progress(0)
    status_text = st.empty()
    
    for i, chunk in enumerate(test_set):
        try:
            query = chunk.page_content[:150]
            results = retriever.invoke(query)
            
            if any(chunk.page_content[:50] in r.page_content for r in results):
                hits += 1
                
            # THE CRITICAL DELAY: 1.5 seconds prevents token blocking
            time.sleep(1.5) 
            status_text.text(f"Testing Point {i+1}/{sample_size} (Rate-limit safe mode)...")
            progress.progress((i + 1) / sample_size)
            
        except Exception:
            st.error(f"API Limit Reached. Stopping test early.")
            sample_size = i if i > 0 else 1
            break
            
    status_text.empty()
    progress.empty()
    return round((hits / sample_size) * 100, 2)

def generate_master_summary(chunks):
    facts = [c.page_content for c in chunks if c.metadata["role"] == "Fact / Background"][:3]
    rulings = [c.page_content for c in chunks if c.metadata["role"] == "Final Ruling"][-3:]
    if not facts: facts = [chunks[0].page_content, chunks[1].page_content]
    if not rulings: rulings = [chunks[-2].page_content, chunks[-1].page_content]
    
    context = "\n... ".join(facts + rulings)
    prompt = f"Write a structured Executive Summary with headings (Core Issue, Arguments, Verdict):\n\n{context}"
    response = client.chat_completion([{"role": "user", "content": prompt}], max_tokens=800)
    return response.choices[0].message.content

def get_suggested_questions(text_sample):
    prompt = f"Generate 3 short legal questions based on this text. Output ONLY the questions, one per line:\n{text_sample}"
    try:
        res = client.chat_completion([{"role": "user", "content": prompt}], max_tokens=100)
        return [q.strip() for q in res.choices[0].message.content.split('\n') if q.strip()][:3]
    except:
        return ["What are the main facts?", "What is the final ruling?", "Which statutes are cited?"]

# ==========================================
# 🎨 CUSTOM UI CONFIGURATION
# ==========================================
st.set_page_config(page_title="LexAI | Legal Engine", page_icon="⚖️", layout="wide")

st.markdown("""
    <style>
    .main-title { font-size: 42px; font-weight: 800; color: #60A5FA; margin-bottom: 0px; }
    .sub-title { font-size: 18px; color: #D1D5DB; margin-bottom: 30px; }
    
    .ai-output-box { background-color: #0F172A; border-left: 6px solid #10B981; padding: 20px; border-radius: 8px; font-size: 16px; line-height: 1.6; color: #E2E8F0; }
    .alignment-box { background-color: #1E293B; border-left: 6px solid #3B82F6; padding: 15px; border-radius: 8px; margin-top: 20px; color: #93C5FD; }
    .metric-box { background-color: #1E293B; border: 1px solid #374151; padding: 15px; border-radius: 8px; color: #D1D5DB; font-size: 14px; margin-bottom: 15px;}
    
    .stButton>button { width: 100%; text-align: left; border: 1px solid #4B5563; background-color: #1F2937; color: white; padding: 10px; transition: 0.3s; }
    .stButton>button:hover { border-color: #60A5FA; color: #60A5FA; }
    
    [data-testid="chatAvatarIcon-user"], [data-testid="chatAvatarIcon-assistant"], [data-testid="stChatMessageAvatar"], [data-testid="stExpander"] svg { display: none !important; }
    </style>
""", unsafe_allow_html=True)

# State Management
if 'retriever' not in st.session_state: st.session_state.retriever = None
if 'suggested_qs' not in st.session_state: st.session_state.suggested_qs = []
if 'current_query' not in st.session_state: st.session_state.current_query = None
if 'real_acc_score' not in st.session_state: st.session_state.real_acc_score = None
def set_query(q): st.session_state.current_query = q

# ==========================================
# 🗄️ SIDEBAR: INGESTION & OPTIONAL 100-POINT TEST
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/6062/6062646.png", width=80)
    st.header("📁 Knowledge Base")
    uploaded_file = st.file_uploader("Upload Legal PDF", type="pdf", label_visibility="collapsed")
    
    if uploaded_file and not st.session_state.retriever:
        with st.spinner("⚙️ Engineering Vector Database..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                path = tmp.name
            
            loader = PyPDFLoader(path)
            docs = loader.load()
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(docs)
            for c in chunks: c.metadata["role"] = classification_pipeline(c.page_content)
            
            # UPDATED: Pure Vector Retriever to avoid LangChain Module Errors
            vs = Chroma.from_documents(chunks, embeddings)
            st.session_state.retriever = vs.as_retriever(search_kwargs={"k": 5})
            
            st.session_state.chunks = chunks
            st.session_state.suggested_qs = get_suggested_questions(chunks[0].page_content[:800])
            st.success("✅ Database Ready!")

    st.divider()
    st.markdown("### 🔬 System Architecture")
    st.markdown('<div class="metric-box"><b>Classification Method:</b> Deterministic Regex Heuristic<br><b>Verification Metric:</b> Live Cosine Similarity</div>', unsafe_allow_html=True)
    
    if st.session_state.retriever:
        st.write("---")
        st.warning("⏱️ The 100-point test takes ~3 minutes due to API rate-limit delays.")
        if st.button("📈 Run Real 100-Point Validation Test"):
            if st.session_state.real_acc_score is None:
                st.session_state.real_acc_score = run_real_accuracy_test(st.session_state.chunks, st.session_state.retriever)
                st.success(f"**Verification Hit-Rate:** {st.session_state.real_acc_score}%")
            else:
                st.success(f"**Cached Verification Hit-Rate:** {st.session_state.real_acc_score}%")
                st.info("Showing previous result to save time and API tokens.")

# ==========================================
# ⚖️ MAIN DASHBOARD: CHAT, SUMMARY & ALIGNMENT
# ==========================================
st.markdown('<p class="main-title">⚖️ LexAI Legal Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Extractive-Abstractive RAG with Verifiable Detail Matching</p>', unsafe_allow_html=True)

if not st.session_state.retriever:
    st.info("👈 Please upload a legal PDF document in the sidebar to begin.")
else:
    # 1. OPTIONAL SUMMARY BUTTON
    with st.expander("📄 **Optional: Generate Full Case Executive Summary**"):
        st.write("Extracts core Facts and Final Rulings to summarize the document without hitting API limits.")
        if st.button("Generate Master Summary"):
            with st.spinner("Analyzing full document..."):
                st.markdown(f'<div class="ai-output-box">{generate_master_summary(st.session_state.chunks)}</div>', unsafe_allow_html=True)

    # 2. SUGGESTED QUESTIONS
    if st.session_state.suggested_qs and st.session_state.current_query is None:
        st.write("### 💡 Suggested Queries")
        for i, q in enumerate(st.session_state.suggested_qs):
            st.button(q, key=f"btn_{i}", on_click=set_query, args=(q,))

    # 3. CHAT INPUT
    user_input = st.chat_input("Enter your legal query for the AI...")
    if user_input: set_query(user_input)

    # 4. QUERY PROCESSING & INLINE VERIFICATION
    if st.session_state.current_query:
        query = st.session_state.current_query
        
        with st.chat_message("user"): st.write(query)
        
        with st.chat_message("assistant"):
            retrieved_docs = st.session_state.retriever.invoke(query)
            context_text = "\n\n".join([f"[{d.metadata['role']}] {d.page_content}" for d in retrieved_docs])
            prompt = f"Summarize strictly based on the extracted paragraphs below.\n\nCONTEXT:\n{context_text}\n\nJUDGE'S QUERY: {query}\n\nSynthesize a clear legal answer:"
            
            # Streaming AI Output
            st.markdown("### Verified Legal Output")
            placeholder = st.empty()
            full_response = ""
            response_stream = client.chat_completion([{"role": "user", "content": prompt}], max_tokens=600, stream=True)
            
            for chunk in response_stream:
                # SAFETY CHECK: Only read if choices exist and content is not None
                if len(chunk.choices) > 0 and chunk.choices[0].delta.content is not None:
                    full_response += chunk.choices[0].delta.content
                    placeholder.markdown(f'<div class="ai-output-box">{full_response}▌</div>', unsafe_allow_html=True)
                    
            placeholder.markdown(f'<div class="ai-output-box">{full_response}</div>', unsafe_allow_html=True)
            
            
            # INSTANT COSINE SIMILARITY CALCULATION (Live dynamic math)
            ans_vec = embeddings.embed_query(full_response)
            highest_score, best_match_idx = 0, 0
            
            for i, d in enumerate(retrieved_docs):
                chunk_vec = embeddings.embed_query(d.page_content)
                score = cosine_similarity([ans_vec], [chunk_vec])[0][0]
                if score > highest_score:
                    highest_score, best_match_idx = score, i
            
            # Print Alignment Box immediately below the text
            st.markdown(f"""
            <div class="alignment-box">
                <strong>📊 Output Verification & Detail Matching</strong><br>
                The system mathematically matched the generated response to <b>Source {best_match_idx + 1} ({retrieved_docs[best_match_idx].metadata['role']})</b> 
                with a live Cosine Similarity of <b>{highest_score*100:.2f}%</b>.
            </div>
            """, unsafe_allow_html=True)
            
            # Audit Trail Expander
            st.write("") 
            with st.expander("🔍 View All 5 Extracted Source Paragraphs (Audit Trail)"):
                for i, d in enumerate(retrieved_docs):
                    if i == best_match_idx:
                        st.success(f"**🟢 SOURCE {i+1} (HIGHEST ALIGNMENT - {d.metadata['role']}):**\n\n{d.page_content}")
                    else:
                        st.info(f"**⚪ SOURCE {i+1} ({d.metadata['role']}):**\n\n{d.page_content}")
                        
        # Reset query state safely
        st.session_state.current_query = None