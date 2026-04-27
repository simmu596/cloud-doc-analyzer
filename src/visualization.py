"""Visualization components for document analysis results."""
from typing import Dict, List

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


class ResultVisualizer:
    """Create interactive visualizations for document analysis."""
    
    @staticmethod
    def show_sentiment_gauge(sentiment: Dict) -> go.Figure:
        """Create a sentiment gauge chart."""
        polarity = sentiment.get("polarity", 0)
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=polarity,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Sentiment Polarity"},
            delta={"reference": 0},
            gauge={
                "axis": {"range": [-1, 1]},
                "bar": {"color": "darkblue"},
                "bgcolor": "white",
                "borderwidth": 2,
                "bordercolor": "gray",
                "steps": [
                    {"range": [-1, -0.3], "color": "red"},
                    {"range": [-0.3, 0.3], "color": "yellow"},
                    {"range": [0.3, 1], "color": "green"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 4},
                    "thickness": 0.75,
                    "value": polarity,
                },
            },
        ))
        fig.update_layout(height=300)
        return fig
    
    @staticmethod
    def show_keyword_chart(keywords: List[Dict]) -> go.Figure:
        """Create horizontal bar chart for keywords."""
        if not keywords:
            return go.Figure()
        
        words = [k["word"] for k in keywords[:15]]
        scores = [k["score"] for k in keywords[:15]]
        
        fig = px.bar(
            x=scores,
            y=words,
            orientation="h",
            title="Top Keywords by TF-IDF Score",
            labels={"x": "Score", "y": "Keyword"},
            color=scores,
            color_continuous_scale="Viridis",
        )
        fig.update_layout(height=400, yaxis={"categoryorder": "total ascending"})
        return fig
    
    @staticmethod
    def show_entity_chart(entities: List[Dict]) -> go.Figure:
        """Create pie chart for entity types."""
        if not entities:
            return go.Figure()
        
        from collections import Counter
        labels = Counter(e["label"] for e in entities)
        
        fig = px.pie(
            names=list(labels.keys()),
            values=list(labels.values()),
            title="Named Entity Distribution",
            hole=0.4,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(height=400)
        return fig
    
    @staticmethod
    def show_readability_metrics(readability: Dict) -> go.Figure:
        """Display readability metrics as a bar chart."""
        if not readability:
            return go.Figure()
        
        metrics = {
            "Flesch Reading Ease": readability.get("flesch_reading_ease", 0),
            "FK Grade Level": readability.get("flesch_kincaid_grade", 0),
        }
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=list(metrics.keys()),
            y=list(metrics.values()),
            marker_color=["#2ecc71", "#3498db"],
            text=[f"{v:.1f}" for v in metrics.values()],
            textposition="auto",
        ))
        fig.update_layout(
            title="Readability Metrics",
            yaxis_title="Score",
            height=350,
        )
        return fig
    
    @staticmethod
    def show_stats_cards(stats: Dict) -> None:
        """Display statistics as Streamlit metric cards."""
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Words", stats.get("total_words", 0))
        col2.metric("Sentences", stats.get("total_sentences", 0))
        col3.metric("Unique Words", stats.get("unique_words", 0))
        col4.metric("Lexical Diversity", f"{stats.get('lexical_diversity', 0):.2%}")
    
    @staticmethod
    def show_processing_stats(stats: Dict) -> None:
        """Display document processing statistics."""
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Files", stats.get("total_files", 0))
        col2.metric("Successful", stats.get("successful", 0), delta=f"-{stats.get('failed', 0)} failed")
        col3.metric("Total Words", stats.get("total_words", 0))
