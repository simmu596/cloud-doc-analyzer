"""
Cloud Native Intelligent Document Analysis System
=================================================
A Streamlit-based application for intelligent document analysis
with cloud storage support, NLP processing, and interactive visualizations.

Author: Cloud AI Team
Version: 1.0.0
"""
import os
import sys
from datetime import datetime
from typing import List

import streamlit as st

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from src.ai_engine import AIAnalyzer
from src.cloud_storage import get_storage_provider
from src.document_processor import DocumentProcessor
from src.utils import format_bytes, logger, setup_logging
from src.visualization import ResultVisualizer

# Page configuration
st.set_page_config(
    page_title="CloudDocAnalyzer AI",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        border-radius: 5px;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
if "combined_text" not in st.session_state:
    st.session_state.combined_text = ""


def render_header():
    """Render application header."""
    st.markdown('<div class="main-header">☁️ CloudDocAnalyzer AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Intelligent Document Analysis & Cloud-Native Processing</div>',
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Render sidebar with configuration options."""
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        # Storage info
        st.subheader("Storage")
        storage_mode = Config.get_storage_mode()
        if storage_mode != "local":
            st.success(f"Cloud storage: **{storage_mode.upper()}**")
        else:
            st.info("Using local storage")
        
        # Upload settings
        st.subheader("Upload Settings")
        max_size = st.slider(
            "Max file size (MB)",
            min_value=5,
            max_value=100,
            value=Config.MAX_UPLOAD_SIZE_MB,
        )
        
        enable_ocr = st.toggle("Enable OCR", value=Config.ENABLE_OCR)
        
        st.subheader("Analysis Options")
        show_entities = st.toggle("Named Entity Recognition", value=True)
        show_sentiment = st.toggle("Sentiment Analysis", value=True)
        show_keywords = st.toggle("Keyword Extraction", value=True)
        show_summary = st.toggle("Document Summarization", value=True)
        
        st.divider()
        st.caption(f"v{Config.APP_VERSION} | Cloud Native Ready")
        
        return {
            "max_size": max_size,
            "enable_ocr": enable_ocr,
            "show_entities": show_entities,
            "show_sentiment": show_sentiment,
            "show_keywords": show_keywords,
            "show_summary": show_summary,
        }


def handle_file_upload(config: dict) -> List[dict]:
    """Handle file uploads and processing."""
    st.subheader("📁 Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Drag and drop files here",
        type=["txt", "pdf", "docx", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        help="Supported formats: TXT, PDF, DOCX, PNG, JPG",
    )
    
    if not uploaded_files:
        st.info("👆 Upload documents to begin analysis")
        return []
    
    results = []
    progress_bar = st.progress(0)
    
    processor = DocumentProcessor(enable_ocr=config["enable_ocr"])
    storage = get_storage_provider()
    
    for idx, uploaded_file in enumerate(uploaded_files):
        progress = (idx + 1) / len(uploaded_files)
        progress_bar.progress(progress, text=f"Processing {uploaded_file.name}...")
        
        # Check file size
        file_size = len(uploaded_file.getvalue())
        if file_size > config["max_size"] * 1024 * 1024:
            st.warning(f"⚠️ {uploaded_file.name} exceeds max size. Skipped.")
            continue
        
        # Process document
        result = processor.process_file(uploaded_file)
        
        if result["success"]:
            # Upload to cloud/local storage
            doc_id = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{idx}"
            storage_meta = storage.upload(
                uploaded_file.getvalue(),
                uploaded_file.name,
                doc_id,
            )
            result["storage"] = storage_meta
            results.append(result)
        else:
            st.error(f"❌ Failed to process {uploaded_file.name}: {result['error']}")
    
    progress_bar.empty()
    
    if results:
        st.success(f"✅ Successfully processed {len(results)} document(s)")
    
    return results


def render_document_preview(results: List[dict]):
    """Render document preview cards."""
    if not results:
        return
    
    st.subheader("📄 Document Preview")
    
    for result in results:
        with st.expander(f"📑 {result['filename']} ({format_bytes(result['file_size'])})"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.text_area(
                    "Extracted Text",
                    result["text"][:2000] + ("..." if len(result["text"]) > 2000 else ""),
                    height=200,
                )
            
            with col2:
                st.markdown("**Metadata**")
                for key, value in result["metadata"].items():
                    st.markdown(f"- **{key.title()}:** {value}")
                
                if "storage" in result:
                    st.markdown("**Storage**")
                    st.json(result["storage"])


def analyze_documents(results: List[dict], config: dict) -> dict:
    """Run AI analysis on extracted text."""
    if not results:
        return None
    
    combined_text = "\n\n".join(r["text"] for r in results if r["success"])
    
    if not combined_text.strip():
        st.warning("No text content found for analysis")
        return None
    
    with st.spinner("🧠 Running AI analysis..."):
        analyzer = AIAnalyzer(spacy_model=Config.SPACY_MODEL)
        analysis = analyzer.analyze(combined_text)
    
    return analysis


def render_analysis_results(analysis: dict, config: dict):
    """Render AI analysis results with visualizations."""
    if not analysis or "error" in analysis:
        st.error("Analysis failed")
        return
    
    st.subheader("🔍 Analysis Results")
    
    # Statistics
    stats = analysis.get("statistics", {})
    ResultVisualizer.show_stats_cards(stats)
    
    st.divider()
    
    # Layout: Summary and Sentiment
    col1, col2 = st.columns(2)
    
    with col1:
        if config["show_summary"]:
            st.markdown("### 📝 Summary")
            summary = analysis.get("summary", {})
            
            with st.container(border=True):
                st.markdown("**Extractive Summary**")
                st.write(summary.get("extractive", "N/A"))
                
                if summary.get("abstractive"):
                    st.divider()
                    st.markdown("**Abstractive Summary**")
                    st.write(summary["abstractive"])
            
            st.caption(f"Original: {summary.get('original_sentences', 0)} sentences")
    
    with col2:
        if config["show_sentiment"]:
            st.markdown("### 😊 Sentiment")
            sentiment = analysis.get("sentiment", {})
            
            fig = ResultVisualizer.show_sentiment_gauge(sentiment)
            st.plotly_chart(fig, use_container_width=True)
            
            col_s1, col_s2 = st.columns(2)
            col_s1.metric("Label", sentiment.get("label", "N/A"))
            col_s2.metric("Subjectivity", f"{sentiment.get('subjectivity', 0):.2f}")
    
    st.divider()
    
    # Layout: Keywords and Entities
    col3, col4 = st.columns(2)
    
    with col3:
        if config["show_keywords"]:
            st.markdown("### 🔑 Keywords")
            keywords = analysis.get("keywords", [])
            
            fig = ResultVisualizer.show_keyword_chart(keywords)
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("View all keywords"):
                for kw in keywords:
                    st.markdown(f"- **{kw['word']}**: {kw['score']}")
    
    with col4:
        if config["show_entities"]:
            st.markdown("### 🏷️ Named Entities")
            entities = analysis.get("entities", [])
            
            fig = ResultVisualizer.show_entity_chart(entities)
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander(f"View all entities ({len(entities)} found)"):
                for ent in entities[:20]:
                    st.markdown(f"- **{ent['text']}** ({ent['label']})")
    
    st.divider()
    
    # Readability
    st.markdown("### 📊 Readability")
    readability = analysis.get("readability", {})
    
    col5, col6 = st.columns([2, 1])
    with col5:
        fig = ResultVisualizer.show_readability_metrics(readability)
        st.plotly_chart(fig, use_container_width=True)
    
    with col6:
        st.markdown("**Interpretation**")
        flesch = readability.get("flesch_reading_ease", 0)
        
        if flesch >= 90:
            level = "Very Easy"
            color = "green"
        elif flesch >= 80:
            level = "Easy"
            color = "green"
        elif flesch >= 70:
            level = "Fairly Easy"
            color = "lightgreen"
        elif flesch >= 60:
            level = "Standard"
            color = "yellow"
        elif flesch >= 50:
            level = "Fairly Difficult"
            color = "orange"
        elif flesch >= 30:
            level = "Difficult"
            color = "red"
        else:
            level = "Very Difficult"
            color = "darkred"
        
        st.markdown(f":{color}[**{level}**]")
        
        fk_grade = readability.get("flesch_kincaid_grade", 0)
        st.markdown(f"**Grade Level:** {fk_grade:.1f}")
    
    # Topics
    topics = analysis.get("topics", [])
    if topics:
        st.markdown("### 🎯 Detected Topics")
        topic_cols = st.columns(min(len(topics), 5))
        for idx, topic in enumerate(topics[:5]):
            with topic_cols[idx]:
                st.markdown(f"```\n{topic}\n```")


def render_footer():
    """Render application footer."""
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.markdown("**CloudDocAnalyzer AI**")
    col2.markdown("Powered by Streamlit + Python NLP")
    col3.markdown(f"v{Config.APP_VERSION} | ☁️ Cloud Ready")


def main():
    """Main application entry point."""
    render_header()
    config = render_sidebar()
    
    # File Upload Section
    results = handle_file_upload(config)
    
    if results:
        # Store in session
        st.session_state.processed_files = results
        st.session_state.combined_text = "\n\n".join(
            r["text"] for r in results if r["success"]
        )
        
        # Document Preview
        render_document_preview(results)
        
        # Processing stats
        processor = DocumentProcessor()
        processor.results = results
        stats = processor.get_stats()
        st.divider()
        ResultVisualizer.show_processing_stats(stats)
        
        # Analysis button
        st.divider()
        if st.button("🚀 Run AI Analysis", type="primary", use_container_width=True):
            analysis = analyze_documents(results, config)
            st.session_state.analysis_results = analysis
        
        # Show previous results if available
        if st.session_state.analysis_results:
            render_analysis_results(st.session_state.analysis_results, config)
    
    render_footer()


if __name__ == "__main__":
    main()
