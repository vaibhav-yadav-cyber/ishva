"""Streamlit frontend for the Groq-powered Advanced RAG PDF Chatbot."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.output_parsers import StrOutputParser

from backend.embeddings import EmbeddingError
from backend.llm import (
    GrokAPIError,
    classify_llm_error,
    get_grok_llm,
    list_available_grok_models,
)
from backend.pdf_loader import (
    EmptyPDFError,
    PDFLoadError,
    ScannedPDFError,
    load_pdf_file,
    remove_uploaded_file,
    save_pdf_bytes,
)
from backend.prompt_templates import QA_PROMPT
from backend.rag_chain import (
    RAGPipeline,
    _no_context_message,
    build_chat_history_messages,
    format_context,
)
from backend.retriever import HybridRetriever, RetrievedChunk
from backend.text_splitter import TextSplittingError, split_documents
from backend.vector_store import VectorStoreError, VectorStoreManager
from config.settings import SUPPORTED_GROK_MODELS, Settings, get_settings
from utils.helpers import (
    compute_file_hash,
    detect_language,
    format_file_size,
    mask_api_key_status,
    sanitize_filename,
    validate_pdf_bytes,
)
from utils.logger import get_logger

logger = get_logger(__name__)

st.set_page_config(
    page_title="Ishva AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg-canvas: #F5F7FB;
        --bg-surface: #FFFFFF;
        --bg-subtle: #F8FAFC;
        --border-soft: #E6E9F2;
        --text-primary: #0F172A;
        --text-secondary: #64748B;
        --text-muted: #94A3B8;
        --accent: #4F6EF7;
        --accent-soft: #EEF2FF;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Outer canvas */
    [data-testid="stAppViewContainer"] {
        background-color: var(--bg-canvas);
        color: var(--text-primary);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* Hide built-in Streamlit Deploy button while preserving the three-dot menu */
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }

    [data-testid="stMain"] {
        position: relative;
        background:
            radial-gradient(circle at 22% 18%, rgba(168, 85, 247, 0.055) 0%, rgba(168, 85, 247, 0) 42%),
            radial-gradient(circle at 78% 24%, rgba(34, 211, 238, 0.05) 0%, rgba(34, 211, 238, 0) 44%),
            radial-gradient(circle at 50% 92%, rgba(99, 132, 255, 0.095) 0%, rgba(167, 243, 208, 0.07) 35%, rgba(245, 247, 251, 0) 70%);
        background-size: 130% 130%;
        animation: ambientBgFlow 18s ease-in-out infinite;
    }

    /* Subtle ambient floating background particles */
    [data-testid="stMain"]::before {
        content: "";
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        opacity: 0.42;
        background-image:
            radial-gradient(circle at 14% 26%, rgba(99, 102, 241, 0.35) 1.5px, transparent 2px),
            radial-gradient(circle at 38% 72%, rgba(168, 85, 247, 0.28) 1.5px, transparent 2px),
            radial-gradient(circle at 64% 34%, rgba(34, 211, 238, 0.32) 1.5px, transparent 2px),
            radial-gradient(circle at 84% 66%, rgba(79, 110, 247, 0.30) 1.5px, transparent 2px),
            radial-gradient(circle at 48% 16%, rgba(139, 92, 246, 0.25) 1px, transparent 1.5px),
            radial-gradient(circle at 26% 86%, rgba(34, 211, 238, 0.24) 1px, transparent 1.5px);
        background-size: 460px 460px;
        animation: particleDrift 26s linear infinite;
    }

    @keyframes ambientBgFlow {
        0%, 100% {
            background-position: 0% 50%;
        }
        50% {
            background-position: 100% 50%;
        }
    }

    @keyframes particleDrift {
        0% {
            transform: translate3d(0, 0, 0);
        }
        50% {
            transform: translate3d(18px, -22px, 0);
        }
        100% {
            transform: translate3d(0, 0, 0);
        }
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 960px;
        padding-top: 1.15rem;
        padding-bottom: 3rem;
    }

    /* Rounded floating futuristic dark-glassmorphism sidebar (~232px fixed on desktop, collapsible on mobile) */
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: 232px !important;
        min-width: 232px !important;
        max-width: 232px !important;
        opacity: 1 !important;
        transform: translateX(0) !important;
    }

    section[data-testid="stSidebar"] {
        box-sizing: border-box !important;
        background-color: var(--bg-canvas) !important;
        border-right: none !important;
        padding: 0.65rem !important;
        overflow: visible !important;
        transition: width 0.36s cubic-bezier(0.22, 1, 0.36, 1),
                    min-width 0.36s cubic-bezier(0.22, 1, 0.36, 1),
                    max-width 0.36s cubic-bezier(0.22, 1, 0.36, 1),
                    padding 0.32s cubic-bezier(0.22, 1, 0.36, 1),
                    opacity 0.28s ease,
                    transform 0.36s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }

    section[data-testid="stSidebar"][aria-expanded="false"] {
        width: 0 !important;
        min-width: 0 !important;
        max-width: 0 !important;
        padding: 0 !important;
        opacity: 0 !important;
        transform: translateX(-14px) !important;
        overflow: hidden !important;
    }

    /* Animated gradient & glassmorphism container */
    section[data-testid="stSidebar"] > div:first-child {
        position: relative !important;
        box-sizing: border-box !important;
        width: 100% !important;
        max-width: 100% !important;
        height: calc(100vh - 1.3rem) !important;
        max-height: calc(100vh - 1.3rem) !important;
        margin: 0 !important;
        padding-top: 0.25rem !important;
        background:
            radial-gradient(circle at 15% 12%, rgba(139, 92, 246, 0.24) 0%, transparent 48%),
            radial-gradient(circle at 86% 24%, rgba(6, 182, 212, 0.20) 0%, transparent 46%),
            radial-gradient(circle at 75% 84%, rgba(236, 72, 153, 0.18) 0%, transparent 50%),
            radial-gradient(circle at 20% 78%, rgba(59, 130, 246, 0.22) 0%, transparent 52%),
            linear-gradient(155deg, rgba(11, 14, 34, 0.95) 0%, rgba(21, 16, 50, 0.93) 48%, rgba(11, 22, 48, 0.95) 100%) !important;
        background-size: 165% 165% !important;
        backdrop-filter: blur(22px) saturate(155%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(155%) !important;
        border: 1px solid rgba(139, 92, 246, 0.34) !important;
        border-radius: 20px !important;
        box-shadow:
            0 12px 36px rgba(10, 12, 32, 0.32),
            0 0 24px rgba(124, 58, 237, 0.18),
            0 0 42px rgba(6, 182, 212, 0.10),
            inset 0 1px 0 rgba(255, 255, 255, 0.14),
            inset 0 0 22px rgba(99, 102, 241, 0.10) !important;
        overflow: hidden !important;
        animation: sidebarGradientWave 16s ease-in-out infinite !important;
        transition: box-shadow 0.35s ease, border-color 0.35s ease !important;
    }

    section[data-testid="stSidebar"] > div:first-child:hover {
        border-color: rgba(56, 189, 248, 0.45) !important;
        box-shadow:
            0 14px 40px rgba(10, 12, 32, 0.36),
            0 0 28px rgba(139, 92, 246, 0.26),
            0 0 48px rgba(34, 211, 238, 0.16),
            inset 0 1px 0 rgba(255, 255, 255, 0.18),
            inset 0 0 26px rgba(168, 85, 247, 0.14) !important;
    }

    /* Moving aurora gradient wave layer */
    section[data-testid="stSidebar"] > div:first-child::before {
        content: "";
        position: absolute;
        inset: -35%;
        pointer-events: none;
        z-index: 0;
        background:
            radial-gradient(ellipse at 25% 20%, rgba(124, 58, 237, 0.30) 0%, transparent 52%),
            radial-gradient(ellipse at 78% 35%, rgba(59, 130, 246, 0.24) 0%, transparent 50%),
            radial-gradient(ellipse at 32% 78%, rgba(6, 182, 212, 0.22) 0%, transparent 52%),
            radial-gradient(ellipse at 76% 82%, rgba(236, 72, 153, 0.22) 0%, transparent 48%);
        filter: blur(26px);
        opacity: 0.78;
        animation: sidebarAuroraDrift 18s ease-in-out infinite alternate;
    }

    /* Subtle glowing edge shimmer */
    section[data-testid="stSidebar"] > div:first-child::after {
        content: "";
        position: absolute;
        inset: 0;
        border-radius: 20px;
        pointer-events: none;
        z-index: 0;
        padding: 1px;
        background: linear-gradient(
            145deg,
            rgba(168, 85, 247, 0.48),
            rgba(59, 130, 246, 0.28),
            rgba(34, 211, 238, 0.44),
            rgba(236, 72, 153, 0.38)
        );
        background-size: 220% 220%;
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        opacity: 0.65;
        animation: sidebarEdgeGlow 9s ease-in-out infinite;
    }

    @keyframes sidebarGradientWave {
        0%, 100% {
            background-position: 0% 25%;
        }
        50% {
            background-position: 100% 75%;
        }
    }

    @keyframes sidebarAuroraDrift {
        0% {
            transform: translate3d(-4%, -3%, 0) rotate(0deg) scale(1);
        }
        50% {
            transform: translate3d(5%, 4%, 0) rotate(6deg) scale(1.06);
        }
        100% {
            transform: translate3d(-2%, 6%, 0) rotate(-4deg) scale(1.02);
        }
    }

    @keyframes sidebarEdgeGlow {
        0%, 100% {
            background-position: 0% 50%;
            opacity: 0.55;
        }
        50% {
            background-position: 100% 50%;
            opacity: 0.85;
        }
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        position: relative;
        z-index: 1;
        box-sizing: border-box !important;
        width: 100% !important;
        height: 100% !important;
        padding: 0.75rem 0.75rem 0.85rem 0.75rem !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        color: #E2E8F0 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar,
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]::-webkit-scrollbar {
        width: 4px;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb,
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, rgba(139, 92, 246, 0.55), rgba(34, 211, 238, 0.55));
        border-radius: 999px;
    }

    /* Hide zero-height marker blocks for nav and history styling hooks */
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:has(.nav-btn):not(:has([class*="st-key-"])),
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:has(.history-btn):not(:has([class*="st-key-"])),
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:has(.history-del-btn):not(:has([class*="st-key-"])) {
        display: none !important;
    }

    /* Dark-glass readability for secondary sidebar controls (Explore, Library, Settings) */
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #E2E8F0;
    }

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #94A3B8 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"],
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
        color: #CBD5E1 !important;
        transition: color 0.2s ease, transform 0.2s ease !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
        color: #22D3EE !important;
        transform: scale(1.06);
    }

    @media (max-width: 768px) {
        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: min(260px, 82vw) !important;
            min-width: min(260px, 82vw) !important;
            max-width: min(260px, 82vw) !important;
        }

        section[data-testid="stSidebar"] {
            padding: 0.5rem !important;
        }

        section[data-testid="stSidebar"] > div:first-child {
            height: calc(100vh - 1rem) !important;
            max-height: calc(100vh - 1rem) !important;
            border-radius: 18px !important;
        }
    }

    /* Brand header & animated AI logo ring inside sidebar */
    .brand-row {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.12rem 0.15rem 0.5rem 0.15rem;
        cursor: default;
    }

    .brand-logo-orb {
        position: relative;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 30px;
        height: 30px;
        border-radius: 10px;
        flex-shrink: 0;
        padding: 2px;
        background: rgba(15, 23, 42, 0.72);
        box-shadow:
            0 0 12px rgba(139, 92, 246, 0.42),
            0 0 22px rgba(34, 211, 238, 0.22);
        animation: sidebarLogoBreathe 3.8s ease-in-out infinite;
        transition: filter 0.3s ease, transform 0.3s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.3s ease;
    }

    .brand-logo-orb::before {
        content: "";
        position: absolute;
        inset: -2px;
        border-radius: 11px;
        padding: 2px;
        background: conic-gradient(
            from 0deg,
            #8B5CF6,
            #3B82F6,
            #06B6D4,
            #EC4899,
            #7C3AED,
            #8B5CF6
        );
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        animation: sidebarLogoSpin 7s linear infinite;
    }

    .brand-logo-orb svg {
        position: relative;
        z-index: 1;
        display: block;
        border-radius: 7px;
    }

    .brand-row:hover .brand-logo-orb {
        filter: brightness(1.22) saturate(1.2);
        transform: scale(1.08);
        box-shadow:
            0 0 18px rgba(168, 85, 247, 0.65),
            0 0 30px rgba(34, 211, 238, 0.42),
            0 0 40px rgba(236, 72, 153, 0.25);
    }

    .brand-row:hover .brand-logo-orb::before {
        animation-duration: 3.5s;
    }

    @keyframes sidebarLogoSpin {
        to {
            transform: rotate(360deg);
        }
    }

    @keyframes sidebarLogoBreathe {
        0%, 100% {
            box-shadow:
                0 0 10px rgba(139, 92, 246, 0.38),
                0 0 18px rgba(34, 211, 238, 0.20);
        }
        50% {
            box-shadow:
                0 0 16px rgba(168, 85, 247, 0.58),
                0 0 26px rgba(34, 211, 238, 0.34);
        }
    }

    .brand-name {
        font-size: 0.98rem;
        font-weight: 700;
        background: linear-gradient(90deg, #F8FAFC 0%, #E0E7FF 55%, #A5F3FC 100%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        letter-spacing: -0.02em;
        white-space: nowrap;
    }

    /* Compact glowing icon buttons in sidebar header */
    section[data-testid="stSidebar"] .st-key-sidebar_new_chat_icon button,
    section[data-testid="stSidebar"] .st-key-sidebar_settings_icon button {
        background: rgba(255, 255, 255, 0.06) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 9px !important;
        color: #CBD5E1 !important;
        padding: 0.2rem 0.35rem !important;
        min-height: 28px !important;
        font-size: 0.85rem !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.2) !important;
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_new_chat_icon button:hover {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.26), rgba(6, 182, 212, 0.24)) !important;
        border-color: rgba(34, 211, 238, 0.55) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px) scale(1.07);
        box-shadow: 0 0 14px rgba(34, 211, 238, 0.34) !important;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_settings_icon button:hover {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.28), rgba(236, 72, 153, 0.24)) !important;
        border-color: rgba(192, 132, 252, 0.55) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px) scale(1.07) rotate(18deg);
        box-shadow: 0 0 14px rgba(168, 85, 247, 0.36) !important;
    }

    /* Sidebar Search item: animated gradient border & neon cyan accent */
    section[data-testid="stSidebar"] .st-key-sidebar_search_input {
        margin-bottom: 0.65rem;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input [data-baseweb="input"] {
        background:
            linear-gradient(rgba(15, 21, 46, 0.86), rgba(15, 21, 46, 0.86)) padding-box,
            linear-gradient(120deg, rgba(6, 182, 212, 0.35), rgba(139, 92, 246, 0.35), rgba(59, 130, 246, 0.35)) border-box !important;
        border: 1px solid transparent !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 14px rgba(2, 6, 23, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
        position: relative;
        transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.24s ease, background 0.24s ease !important;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input [data-baseweb="input"]:hover {
        transform: scale(1.015);
        background:
            linear-gradient(rgba(18, 26, 56, 0.92), rgba(18, 26, 56, 0.92)) padding-box,
            linear-gradient(120deg, #06B6D4, #3B82F6, #A855F7, #EC4899, #06B6D4) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 3.2s linear infinite;
        box-shadow: 0 0 16px rgba(34, 211, 238, 0.24), 0 4px 16px rgba(2, 6, 23, 0.38) !important;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input [data-baseweb="input"]:focus-within {
        transform: scale(1.015);
        background:
            linear-gradient(rgba(19, 28, 62, 0.96), rgba(19, 28, 62, 0.96)) padding-box,
            linear-gradient(120deg, #22D3EE, #3B82F6, #A855F7, #EC4899, #22D3EE) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 2.6s linear infinite;
        box-shadow: 0 0 20px rgba(34, 211, 238, 0.34), 0 0 0 2px rgba(34, 211, 238, 0.16) !important;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input input {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        font-size: 0.85rem !important;
        padding: 0.52rem 2.35rem 0.52rem 2.15rem !important;
        color: #F1F5F9 !important;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='%2322D3EE' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: 0.72rem center;
        background-size: 15px 15px;
        transition: background-position 0.25s ease !important;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input [data-baseweb="input"]:hover input,
    section[data-testid="stSidebar"] .st-key-sidebar_search_input [data-baseweb="input"]:focus-within input {
        background-position: 0.78rem center;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input input::placeholder {
        color: #94A3B8 !important;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input [data-baseweb="input"]::after {
        content: "⌘";
        position: absolute;
        right: 0.55rem;
        top: 50%;
        transform: translateY(-50%);
        width: 22px;
        height: 22px;
        border-radius: 7px;
        background: rgba(6, 182, 212, 0.16);
        border: 1px solid rgba(34, 211, 238, 0.28);
        color: #67E8F9;
        font-size: 0.78rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: center;
        pointer-events: none;
        box-shadow: 0 0 8px rgba(34, 211, 238, 0.2);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }

    section[data-testid="stSidebar"] .st-key-sidebar_search_input [data-baseweb="input"]:hover::after {
        transform: translateY(-50%) scale(1.08);
        box-shadow: 0 0 12px rgba(34, 211, 238, 0.4);
    }

    /* Other sidebar text inputs (e.g. Custom Model Override in Settings) */
    section[data-testid="stSidebar"] [data-testid="stTextInput"]:not(.st-key-sidebar_search_input) [data-baseweb="input"] {
        background: rgba(15, 23, 42, 0.72) !important;
        border: 1px solid rgba(139, 92, 246, 0.3) !important;
        border-radius: 12px !important;
    }

    section[data-testid="stSidebar"] [data-testid="stTextInput"]:not(.st-key-sidebar_search_input) input {
        color: #F1F5F9 !important;
        background: transparent !important;
    }

    /* Status badges inside uploaded/indexed document cards */
    .status-badge {
        display: inline-block;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 600;
        margin-top: 0.2rem;
    }

    .status-pending {
        background: #FEF3C7;
        color: #B45309;
    }

    .status-processed {
        background: #D1FAE5;
        color: #047857;
    }

    .status-duplicate {
        background: #E2E8F0;
        color: #475569;
    }

    .status-error {
        background: #FEE2E2;
        color: #B91C1C;
        animation: uploadErrorShake 0.38s ease-in-out both;
    }

    @keyframes uploadErrorShake {
        0%, 100% { transform: translateX(0); }
        25% { transform: translateX(-4px); }
        75% { transform: translateX(4px); }
    }

    .staged-banner {
        background: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(226, 232, 240, 0.88);
        border-radius: 16px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }

    .staged-banner:hover {
        border-color: rgba(129, 140, 248, 0.45);
        box-shadow: 0 10px 26px rgba(79, 110, 247, 0.08);
    }

    /* Chat input attachment (+) button polish */
    [data-testid="stChatInputFileUploadButton"] button {
        border-radius: 10px !important;
        color: var(--accent) !important;
        background: var(--accent-soft) !important;
        transition: background-color 0.15s ease, transform 0.12s ease !important;
    }

    [data-testid="stChatInputFileUploadButton"] button:hover {
        background: #DFE7FF !important;
        transform: scale(1.04);
    }

    /* Futuristic animated sidebar navigation items (Home, Explore, Library, History) */
    @keyframes navBorderFlow {
        0%, 100% {
            background-position: 0% 50%, 0% 50%;
        }
        50% {
            background-position: 0% 50%, 100% 50%;
        }
    }

    @keyframes sidebarIconFloat {
        0%, 100% {
            transform: translateY(0px);
        }
        50% {
            transform: translateY(-2px);
        }
    }

    @keyframes activeIndicatorSlide {
        0% {
            opacity: 0;
            transform: translateY(-50%) scaleY(0.35);
        }
        100% {
            opacity: 1;
            transform: translateY(-50%) scaleY(1);
        }
    }

    section[data-testid="stSidebar"] div[class*="st-key-nav_"] {
        margin-bottom: 0.22rem !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button {
        position: relative !important;
        overflow: hidden !important;
        justify-content: flex-start !important;
        align-items: center !important;
        gap: 0.65rem !important;
        border-radius: 12px !important;
        font-size: 0.87rem !important;
        font-weight: 500 !important;
        padding: 0.48rem 0.65rem 0.48rem 0.78rem !important;
        min-height: 38px !important;
        white-space: nowrap !important;
        color: #CBD5E1 !important;
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(148, 163, 184, 0.10) !important;
        box-shadow: none !important;
        transition:
            transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
            background 0.26s ease,
            border-color 0.26s ease,
            box-shadow 0.26s ease,
            color 0.22s ease !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button p {
        white-space: nowrap !important;
        margin: 0 !important;
        color: inherit !important;
        transition: transform 0.22s ease, color 0.22s ease !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button::before {
        content: "";
        width: 17px;
        height: 17px;
        flex-shrink: 0;
        background-repeat: no-repeat;
        background-position: center;
        background-size: 17px 17px;
        opacity: 0.92;
        animation: sidebarIconFloat 3.6s ease-in-out infinite;
        transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), filter 0.26s ease, opacity 0.22s ease;
    }

    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button:hover {
        color: #FFFFFF !important;
        transform: translateX(3px) scale(1.018) !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button:hover::before {
        transform: translateY(-2px) scale(1.16) rotate(-5deg);
        opacity: 1;
    }

    /* Unique coordinated colorful icons & hover accents per navigation item */
    /* 1. Home -> Electric Blue */
    section[data-testid="stSidebar"] .st-key-nav_home button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='%2360A5FA' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 10.5 12 3l9 7.5'/%3E%3Cpath d='M5 9.5V19a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V9.5'/%3E%3Cpath d='M9 21v-6a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v6'/%3E%3C/svg%3E");
        filter: drop-shadow(0 0 6px rgba(96, 165, 250, 0.45));
        animation-delay: 0s;
    }

    section[data-testid="stSidebar"] .st-key-nav_home button:hover {
        border: 1px solid transparent !important;
        background:
            linear-gradient(125deg, rgba(30, 58, 138, 0.62), rgba(29, 78, 216, 0.44), rgba(14, 116, 144, 0.36)) padding-box,
            linear-gradient(120deg, #3B82F6, #22D3EE, #8B5CF6, #3B82F6) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 3s linear infinite;
        box-shadow: 0 4px 18px rgba(59, 130, 246, 0.28), 0 0 14px rgba(34, 211, 238, 0.16) !important;
    }

    section[data-testid="stSidebar"] .st-key-nav_home button:hover::before {
        filter: drop-shadow(0 0 10px rgba(96, 165, 250, 0.9));
    }

    /* 2. Explore -> Vibrant Violet / Purple */
    section[data-testid="stSidebar"] .st-key-nav_explore button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='%23C084FC' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9.5'/%3E%3Cpolygon points='16 8 13.8 13.8 8 16 10.2 10.2 16 8'/%3E%3C/svg%3E");
        filter: drop-shadow(0 0 6px rgba(192, 132, 252, 0.45));
        animation-delay: 0.45s;
    }

    section[data-testid="stSidebar"] .st-key-nav_explore button:hover {
        border: 1px solid transparent !important;
        background:
            linear-gradient(125deg, rgba(88, 28, 135, 0.62), rgba(109, 40, 217, 0.45), rgba(59, 130, 246, 0.34)) padding-box,
            linear-gradient(120deg, #A855F7, #EC4899, #3B82F6, #A855F7) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 3s linear infinite;
        box-shadow: 0 4px 18px rgba(168, 85, 247, 0.30), 0 0 14px rgba(236, 72, 153, 0.16) !important;
    }

    section[data-testid="stSidebar"] .st-key-nav_explore button:hover::before {
        transform: translateY(-2px) scale(1.16) rotate(22deg);
        filter: drop-shadow(0 0 10px rgba(192, 132, 252, 0.92));
    }

    /* 3. Library -> Magenta / Pink */
    section[data-testid="stSidebar"] .st-key-nav_library button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='%23F472B6' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M2 6a2 2 0 0 1 2-2h5a3 3 0 0 1 3 3v13a2 2 0 0 0-2-2H4a2 2 0 0 1-2-2V6Z'/%3E%3Cpath d='M22 6a2 2 0 0 0-2-2h-5a3 3 0 0 0-3 3v13a2 2 0 0 1 2-2h6a2 2 0 0 0 2-2V6Z'/%3E%3C/svg%3E");
        filter: drop-shadow(0 0 6px rgba(244, 114, 182, 0.45));
        animation-delay: 0.9s;
    }

    section[data-testid="stSidebar"] .st-key-nav_library button:hover {
        border: 1px solid transparent !important;
        background:
            linear-gradient(125deg, rgba(131, 24, 67, 0.60), rgba(157, 23, 77, 0.45), rgba(124, 58, 237, 0.38)) padding-box,
            linear-gradient(120deg, #EC4899, #8B5CF6, #22D3EE, #EC4899) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 3s linear infinite;
        box-shadow: 0 4px 18px rgba(236, 72, 153, 0.28), 0 0 14px rgba(168, 85, 247, 0.16) !important;
    }

    section[data-testid="stSidebar"] .st-key-nav_library button:hover::before {
        filter: drop-shadow(0 0 10px rgba(244, 114, 182, 0.95));
    }

    /* 4. History -> Electric Cyan */
    section[data-testid="stSidebar"] .st-key-nav_history button::before {
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='%2322D3EE' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9.5'/%3E%3Cpolyline points='12 7 12 12 15.5 14'/%3E%3C/svg%3E");
        filter: drop-shadow(0 0 6px rgba(34, 211, 238, 0.45));
        animation-delay: 1.35s;
    }

    section[data-testid="stSidebar"] .st-key-nav_history button:hover {
        border: 1px solid transparent !important;
        background:
            linear-gradient(125deg, rgba(14, 116, 144, 0.60), rgba(8, 145, 178, 0.44), rgba(79, 70, 229, 0.38)) padding-box,
            linear-gradient(120deg, #06B6D4, #3B82F6, #A855F7, #06B6D4) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 3s linear infinite;
        box-shadow: 0 4px 18px rgba(6, 182, 212, 0.28), 0 0 14px rgba(59, 130, 246, 0.16) !important;
    }

    section[data-testid="stSidebar"] .st-key-nav_history button:hover::before {
        filter: drop-shadow(0 0 10px rgba(34, 211, 238, 0.95));
    }

    /* Active navigation state: animated gradient fill, glowing left indicator & soft neon aura */
    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div[class*="st-key-nav_"] button {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border: 1px solid transparent !important;
        transform: translateX(2px);
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div[class*="st-key-nav_"] button::after {
        content: "";
        position: absolute;
        left: 4px;
        top: 50%;
        width: 3.5px;
        height: 62%;
        border-radius: 999px;
        transform: translateY(-50%);
        animation: activeIndicatorSlide 0.3s cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_home button {
        background:
            linear-gradient(120deg, rgba(59, 130, 246, 0.42), rgba(99, 102, 241, 0.34), rgba(6, 182, 212, 0.30)) padding-box,
            linear-gradient(120deg, #60A5FA, #22D3EE, #818CF8, #60A5FA) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 4s linear infinite;
        box-shadow: 0 0 18px rgba(59, 130, 246, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_home button::after {
        background: linear-gradient(180deg, #60A5FA, #22D3EE);
        box-shadow: 0 0 10px rgba(96, 165, 250, 0.95);
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_explore button {
        background:
            linear-gradient(120deg, rgba(139, 92, 246, 0.44), rgba(168, 85, 247, 0.34), rgba(236, 72, 153, 0.28)) padding-box,
            linear-gradient(120deg, #C084FC, #EC4899, #60A5FA, #C084FC) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 4s linear infinite;
        box-shadow: 0 0 18px rgba(168, 85, 247, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_explore button::after {
        background: linear-gradient(180deg, #C084FC, #EC4899);
        box-shadow: 0 0 10px rgba(192, 132, 252, 0.95);
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_library button {
        background:
            linear-gradient(120deg, rgba(236, 72, 153, 0.40), rgba(168, 85, 247, 0.34), rgba(59, 130, 246, 0.28)) padding-box,
            linear-gradient(120deg, #F472B6, #A855F7, #22D3EE, #F472B6) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 4s linear infinite;
        box-shadow: 0 0 18px rgba(236, 72, 153, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_library button::after {
        background: linear-gradient(180deg, #F472B6, #A855F7);
        box-shadow: 0 0 10px rgba(244, 114, 182, 0.95);
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_history button {
        background:
            linear-gradient(120deg, rgba(6, 182, 212, 0.42), rgba(59, 130, 246, 0.34), rgba(139, 92, 246, 0.30)) padding-box,
            linear-gradient(120deg, #22D3EE, #60A5FA, #A855F7, #22D3EE) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: navBorderFlow 4s linear infinite;
        box-shadow: 0 0 18px rgba(34, 211, 238, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
    }

    section[data-testid="stSidebar"] div:has(.nav-btn-active):not(:has([class*="st-key-"])) + div.st-key-nav_history button::after {
        background: linear-gradient(180deg, #22D3EE, #60A5FA);
        box-shadow: 0 0 10px rgba(34, 211, 238, 0.95);
    }

    /* Secondary sidebar action buttons (Quick Prompts, New Chat, Back, Reload, Clear) */
    section[data-testid="stSidebar"] div[class*="st-key-explore_q_"] button,
    section[data-testid="stSidebar"] .st-key-history_new_chat_btn button,
    section[data-testid="stSidebar"] .st-key-settings_back_btn button,
    section[data-testid="stSidebar"] .st-key-sidebar_reload_env button,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:not([class*="nav_"]) {
        background: rgba(255, 255, 255, 0.06) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        color: #E2E8F0 !important;
        border-radius: 10px !important;
        transition: all 0.22s ease !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-explore_q_"] button:hover,
    section[data-testid="stSidebar"] .st-key-history_new_chat_btn button:hover,
    section[data-testid="stSidebar"] .st-key-settings_back_btn button:hover,
    section[data-testid="stSidebar"] .st-key-sidebar_reload_env button:hover {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.28), rgba(6, 182, 212, 0.24)) !important;
        border-color: rgba(168, 85, 247, 0.52) !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 14px rgba(139, 92, 246, 0.28) !important;
        transform: translateY(-1px);
    }

    .sidebar-section-label {
        font-size: 0.71rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #94A3B8;
        margin: 0.85rem 0 0.3rem 0.45rem;
    }

    /* Independent scrolling container for sidebar chat history */
    @keyframes historyFadeSlideIn {
        0% {
            opacity: 0;
            transform: translate3d(-8px, 4px, 0);
        }
        100% {
            opacity: 1;
            transform: translate3d(0, 0, 0);
        }
    }

    .st-key-sidebar_history_scroll {
        max-height: calc(100vh - 350px);
        overflow-y: auto !important;
        overflow-x: hidden !important;
        padding-right: 0.15rem;
        scroll-behavior: smooth;
    }

    .st-key-sidebar_history_scroll::-webkit-scrollbar {
        width: 4px;
    }

    .st-key-sidebar_history_scroll::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, rgba(139, 92, 246, 0.55), rgba(34, 211, 238, 0.55));
        border-radius: 999px;
    }

    .st-key-sidebar_history_scroll [data-testid="stHorizontalBlock"] {
        animation: historyFadeSlideIn 0.34s cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    /* Interactive chat history item & delete buttons */
    section[data-testid="stSidebar"] div[class*="st-key-open_conv_"] button {
        position: relative !important;
        justify-content: flex-start !important;
        text-align: left !important;
        background: rgba(255, 255, 255, 0.02) !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        border-radius: 9px !important;
        padding: 0.32rem 0.5rem !important;
        min-height: 30px !important;
        font-size: 0.80rem !important;
        font-weight: 400 !important;
        color: #CBD5E1 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        width: 100% !important;
        transition:
            transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
            padding-left 0.22s ease,
            background 0.22s ease,
            border-color 0.22s ease,
            box-shadow 0.22s ease,
            color 0.2s ease !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-open_conv_"] button p {
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        color: inherit !important;
        margin: 0 !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-open_conv_"] button:hover {
        background: linear-gradient(120deg, rgba(139, 92, 246, 0.26), rgba(59, 130, 246, 0.22), rgba(6, 182, 212, 0.22)) !important;
        border-color: rgba(168, 85, 247, 0.42) !important;
        color: #FFFFFF !important;
        padding-left: 0.68rem !important;
        transform: translateX(3px);
        box-shadow: 0 0 12px rgba(139, 92, 246, 0.22) !important;
    }

    section[data-testid="stSidebar"] div:has(.history-btn-active):not(:has([class*="st-key-"])) + div[class*="st-key-open_conv_"] button {
        background: linear-gradient(120deg, rgba(99, 102, 241, 0.36), rgba(168, 85, 247, 0.28), rgba(6, 182, 212, 0.24)) !important;
        border-color: rgba(34, 211, 238, 0.48) !important;
        color: #FFFFFF !important;
        font-weight: 500 !important;
        padding-left: 0.72rem !important;
        box-shadow:
            inset 3px 0 0 #22D3EE,
            0 0 14px rgba(34, 211, 238, 0.22) !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-del_conv_"] button {
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        border-radius: 8px !important;
        padding: 0.2rem 0.15rem !important;
        min-height: 28px !important;
        font-size: 0.78rem !important;
        color: #94A3B8 !important;
        opacity: 0.68;
        transition: all 0.2s ease !important;
    }

    section[data-testid="stSidebar"] div[class*="st-key-del_conv_"] button:hover {
        color: #FDA4AF !important;
        background: rgba(239, 68, 68, 0.20) !important;
        border-color: rgba(244, 63, 94, 0.45) !important;
        box-shadow: 0 0 10px rgba(244, 63, 94, 0.26) !important;
        opacity: 1;
        transform: scale(1.08);
    }

    section[data-testid="stSidebar"] .doc-card {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(139, 92, 246, 0.28);
        color: #E2E8F0;
    }

    section[data-testid="stSidebar"] .doc-card-meta {
        color: #94A3B8;
    }

    .doc-card {
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        padding: 0.58rem 0.75rem;
        border-radius: 12px;
        border: 1px solid rgba(226, 232, 240, 0.88);
        margin-bottom: 0.45rem;
        font-size: 0.82rem;
        color: var(--text-primary);
        line-height: 1.35;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.03);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }

    .doc-card:hover {
        transform: translateY(-1px);
        border-color: rgba(129, 140, 248, 0.45);
        box-shadow: 0 6px 18px rgba(79, 110, 247, 0.08);
    }

    .doc-card-meta {
        color: var(--text-secondary);
        font-size: 0.74rem;
        margin-top: 0.15rem;
    }

    .history-item {
        font-size: 0.84rem;
        color: #CBD5E1;
        padding: 0.36rem 0.55rem;
        border-radius: 8px;
        white-space: nowrap;
        overflow: hidden;
        -webkit-mask-image: linear-gradient(90deg, #000 72%, transparent 100%);
        mask-image: linear-gradient(90deg, #000 72%, transparent 100%);
        transition: background-color 0.18s ease, color 0.18s ease, transform 0.18s ease;
    }

    .history-item:hover {
        background: linear-gradient(120deg, rgba(139, 92, 246, 0.24), rgba(6, 182, 212, 0.20));
        color: #FFFFFF;
        transform: translateX(3px);
    }

    /* Hero empty state (BeeBot-inspired) */
    .hero-wrap {
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
        padding: 3.25rem 1rem 1.75rem 1rem;
    }

    .hero-orb {
        position: relative;
        width: 74px;
        height: 74px;
        border-radius: 50%;
        margin-bottom: 1.4rem;
        overflow: hidden;
        transform-style: preserve-3d;
        will-change: transform, box-shadow, background-position;
        background:
            radial-gradient(circle at 30% 25%, rgba(255, 255, 255, 0.95) 0%, rgba(255, 255, 255, 0) 45%),
            radial-gradient(circle at 72% 75%, rgba(167, 243, 208, 0.75) 0%, rgba(167, 243, 208, 0) 55%),
            radial-gradient(circle at 25% 65%, rgba(165, 180, 252, 0.85) 0%, rgba(165, 180, 252, 0) 60%),
            linear-gradient(135deg, #DBEAFE 0%, #C7D2FE 48%, #E0E7FF 100%);
        background-size: 160% 160%;
        box-shadow:
            inset -6px -10px 18px rgba(99, 102, 241, 0.22),
            inset 6px 6px 14px rgba(255, 255, 255, 0.9),
            0 12px 32px rgba(79, 110, 247, 0.22),
            0 0 24px rgba(168, 85, 247, 0.14),
            0 0 36px rgba(34, 211, 238, 0.10);
        animation:
            orbFloatBreathe 6.5s ease-in-out infinite,
            orbGradientFlow 12s ease-in-out infinite,
            orbAuraPulse 5.5s ease-in-out infinite;
        transition: filter 0.6s ease, box-shadow 0.6s ease;
    }

    .hero-orb::before {
        content: "";
        position: absolute;
        inset: -18%;
        border-radius: 50%;
        pointer-events: none;
        background: conic-gradient(
            from 0deg,
            rgba(165, 180, 252, 0.34),
            rgba(103, 232, 249, 0.26),
            rgba(196, 181, 253, 0.32),
            rgba(255, 255, 255, 0.30),
            rgba(165, 180, 252, 0.34)
        );
        mix-blend-mode: soft-light;
        will-change: transform;
        animation: orbRotate3D 18s linear infinite;
    }

    .hero-orb::after {
        content: "";
        position: absolute;
        top: 10%;
        left: 16%;
        width: 38%;
        height: 24%;
        border-radius: 50%;
        pointer-events: none;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.85) 0%, rgba(255, 255, 255, 0) 75%);
        transform: rotate(-22deg);
    }

    /* Centralized animation-state synchronization for AI orb */
    [data-testid="stAppViewContainer"]:has([data-anim-state="question_submitted"]) .hero-orb {
        filter: brightness(1.08) saturate(1.14);
        animation:
            orbFloatBreathe 4.2s ease-in-out infinite,
            orbGradientFlow 7s ease-in-out infinite,
            orbAuraActive 3s ease-in-out infinite;
    }

    [data-testid="stAppViewContainer"]:has([data-anim-state="retrieving"], .rag-neural-card) .hero-orb {
        filter: brightness(1.06) saturate(1.16);
        animation:
            orbFloatBreathe 3.4s ease-in-out infinite,
            orbGradientFlow 5.5s ease-in-out infinite,
            orbAuraRetrieving 2s ease-in-out infinite;
    }

    [data-testid="stAppViewContainer"]:has([data-anim-state="retrieving"], .rag-neural-card) .hero-orb::before {
        animation: orbRotate3D 8s linear infinite;
    }

    [data-testid="stAppViewContainer"]:has([data-anim-state="generating"], [data-testid="stSpinner"], [data-testid="stChatInputStopButton"], [data-testid="stStatusWidget"], .ai-thinking-card) .hero-orb {
        filter: brightness(1.1) saturate(1.2);
        animation:
            orbFloatBreathe 2.6s ease-in-out infinite,
            orbGradientFlow 4s ease-in-out infinite,
            orbAuraActive 2s ease-in-out infinite;
    }

    [data-testid="stAppViewContainer"]:has([data-anim-state="generating"], [data-testid="stSpinner"], [data-testid="stChatInputStopButton"], [data-testid="stStatusWidget"], .ai-thinking-card) .hero-orb::before {
        animation: orbRotate3D 5.5s linear infinite;
    }

    @keyframes orbAuraRetrieving {
        0%, 100% {
            box-shadow:
                inset -6px -10px 18px rgba(99, 102, 241, 0.25),
                inset 6px 6px 14px rgba(255, 255, 255, 0.94),
                0 0 0 0 rgba(34, 211, 238, 0.35),
                0 12px 34px rgba(79, 110, 247, 0.32),
                0 0 30px rgba(168, 85, 247, 0.22);
        }
        50% {
            box-shadow:
                inset -6px -10px 18px rgba(99, 102, 241, 0.30),
                inset 6px 6px 14px rgba(255, 255, 255, 0.98),
                0 0 0 12px rgba(34, 211, 238, 0),
                0 14px 40px rgba(34, 211, 238, 0.34),
                0 0 38px rgba(168, 85, 247, 0.28);
        }
    }

    @keyframes orbFloatBreathe {
        0%, 100% {
            transform: translate3d(0, 0px, 0) scale(1);
        }
        50% {
            transform: translate3d(0, -6px, 0) scale(1.038);
        }
    }

    @keyframes orbGradientFlow {
        0%, 100% {
            background-position: 15% 20%;
        }
        50% {
            background-position: 85% 80%;
        }
    }

    @keyframes orbRotate3D {
        0% {
            transform: perspective(220px) rotate3d(1, 1, 0, 12deg) rotate(0deg);
        }
        50% {
            transform: perspective(220px) rotate3d(-1, 1, 0, 12deg) rotate(180deg);
        }
        100% {
            transform: perspective(220px) rotate3d(1, 1, 0, 12deg) rotate(360deg);
        }
    }

    @keyframes orbAuraPulse {
        0%, 100% {
            box-shadow:
                inset -6px -10px 18px rgba(99, 102, 241, 0.22),
                inset 6px 6px 14px rgba(255, 255, 255, 0.90),
                0 12px 30px rgba(79, 110, 247, 0.22),
                0 0 22px rgba(168, 85, 247, 0.14),
                0 0 34px rgba(34, 211, 238, 0.10);
        }
        50% {
            box-shadow:
                inset -6px -10px 18px rgba(99, 102, 241, 0.28),
                inset 6px 6px 14px rgba(255, 255, 255, 0.96),
                0 14px 38px rgba(79, 110, 247, 0.34),
                0 0 30px rgba(168, 85, 247, 0.22),
                0 0 46px rgba(34, 211, 238, 0.20);
        }
    }

    @keyframes orbAuraActive {
        0%, 100% {
            box-shadow:
                inset -6px -10px 18px rgba(99, 102, 241, 0.28),
                inset 6px 6px 14px rgba(255, 255, 255, 0.96),
                0 12px 38px rgba(79, 110, 247, 0.38),
                0 0 34px rgba(168, 85, 247, 0.28),
                0 0 52px rgba(34, 211, 238, 0.26);
        }
        50% {
            box-shadow:
                inset -6px -10px 18px rgba(99, 102, 241, 0.34),
                inset 6px 6px 14px rgba(255, 255, 255, 1.0),
                0 16px 44px rgba(79, 110, 247, 0.48),
                0 0 42px rgba(168, 85, 247, 0.34),
                0 0 60px rgba(34, 211, 238, 0.32);
        }
    }

    @media (prefers-reduced-motion: reduce) {
        [data-testid="stMain"],
        [data-testid="stMain"]::before,
        .hero-orb,
        .hero-orb::before,
        [data-testid="stAppViewContainer"]:has([data-testid="stSpinner"], [data-testid="stChatInputStopButton"], [data-testid="stStatusWidget"], .rag-neural-card, .ai-thinking-card) .hero-orb,
        [data-testid="stAppViewContainer"]:has([data-testid="stSpinner"], [data-testid="stChatInputStopButton"], [data-testid="stStatusWidget"], .rag-neural-card, .ai-thinking-card) .hero-orb::before,
        [data-testid="stChatMessage"],
        [data-testid="stChatInput"],
        [data-testid="stExpanderDetails"],
        [data-testid="stProgress"] > div > div > div,
        .ai-thinking-dot,
        .rag-neural-svg *,
        .staged-banner,
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div:first-child,
        section[data-testid="stSidebar"] > div:first-child::before,
        section[data-testid="stSidebar"] > div:first-child::after,
        section[data-testid="stSidebar"] *,
        section[data-testid="stSidebar"] *::before,
        section[data-testid="stSidebar"] *::after,
        .brand-logo-orb,
        .brand-logo-orb::before {
            animation: none !important;
            transition: none !important;
        }
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 600;
        line-height: 1.24;
        letter-spacing: -0.025em;
        color: var(--text-primary);
        margin: 0;
    }

    .hero-title .accent {
        color: var(--accent);
    }

    .hero-subtitle {
        margin-top: 0.7rem;
        max-width: 540px;
        font-size: 0.92rem;
        line-height: 1.55;
        color: var(--text-secondary);
    }

    /* Suggestion pills (glassmorphism) */
    .suggestion-wrap button {
        background: rgba(255, 255, 255, 0.78) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(226, 232, 240, 0.9) !important;
        border-radius: 14px !important;
        color: var(--text-primary) !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        padding: 0.65rem 0.9rem !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.035) !important;
        text-align: left !important;
        transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease, border-color 0.2s ease, color 0.2s ease;
    }

    .suggestion-wrap button:hover {
        border-color: rgba(79, 110, 247, 0.55) !important;
        color: var(--accent) !important;
        background: rgba(255, 255, 255, 0.94) !important;
        box-shadow: 0 8px 22px rgba(79, 110, 247, 0.12) !important;
        transform: translateY(-2px);
    }

    /* Chat messages: user slide-in & AI fade-up with glassmorphism */
    @keyframes messageFadeSlideIn {
        0% {
            opacity: 0;
            transform: translateY(10px) scale(0.992);
        }
        100% {
            opacity: 1;
            transform: translateY(0) scale(1);
        }
    }

    @keyframes userMsgSlideIn {
        0% {
            opacity: 0;
            transform: translate3d(14px, 6px, 0);
        }
        100% {
            opacity: 1;
            transform: translate3d(0, 0, 0);
        }
    }

    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.84);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(226, 232, 240, 0.88);
        border-radius: 18px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 18px rgba(15, 23, 42, 0.03);
        transition: box-shadow 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
        animation: messageFadeSlideIn 0.34s cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        animation: userMsgSlideIn 0.3s cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: rgba(199, 210, 254, 0.85);
        box-shadow: 0 8px 24px rgba(79, 110, 247, 0.06);
    }

    /* Thinking indicator ("AI is thinking..." + glowing dots + moving gradient loader) */
    .ai-thinking-card {
        display: inline-flex;
        flex-direction: column;
        gap: 0.42rem;
        padding: 0.55rem 0.95rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(238, 242, 255, 0.92) 0%, rgba(243, 232, 255, 0.88) 100%);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(129, 140, 248, 0.3);
        box-shadow: 0 4px 16px rgba(79, 110, 247, 0.08);
        animation: messageFadeSlideIn 0.25s ease-out both;
        min-width: 220px;
    }

    .ai-thinking-row {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        font-size: 0.84rem;
        font-weight: 500;
        color: #4338CA;
    }

    .ai-thinking-stage {
        font-size: 0.74rem;
        color: #64748B;
        font-weight: 500;
    }

    .ai-thinking-bar {
        height: 3px;
        width: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #4F6EF7 0%, #A855F7 35%, #22D3EE 70%, #4F6EF7 100%);
        background-size: 200% 100%;
        animation: progressShimmer 1.6s linear infinite;
    }

    .ai-thinking-dots {
        display: inline-flex;
        align-items: center;
        gap: 4px;
    }

    .ai-thinking-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: linear-gradient(135deg, #4F6EF7, #22D3EE);
        animation: thinkingDotBounce 1.2s ease-in-out infinite;
    }

    .ai-thinking-dot:nth-child(2) {
        background: linear-gradient(135deg, #8B5CF6, #4F6EF7);
        animation-delay: 0.18s;
    }

    .ai-thinking-dot:nth-child(3) {
        background: linear-gradient(135deg, #22D3EE, #A855F7);
        animation-delay: 0.36s;
    }

    @keyframes thinkingDotBounce {
        0%, 80%, 100% {
            transform: translateY(0) scale(0.85);
            opacity: 0.45;
        }
        40% {
            transform: translateY(-4px) scale(1.15);
            opacity: 1;
        }
    }

    /* Neural network RAG retrieval visualization */
    .rag-neural-card {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        padding: 0.65rem 0.95rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(248, 250, 252, 0.95) 0%, rgba(238, 242, 255, 0.92) 55%, rgba(236, 254, 255, 0.9) 100%);
        border: 1px solid rgba(99, 102, 241, 0.22);
        box-shadow: 0 4px 16px rgba(79, 110, 247, 0.08);
        animation: messageFadeSlideIn 0.25s ease-out both;
    }

    .rag-neural-text {
        display: flex;
        flex-direction: column;
        gap: 0.1rem;
    }

    .rag-neural-title {
        font-size: 0.84rem;
        font-weight: 600;
        color: #1E293B;
    }

    .rag-neural-sub {
        font-size: 0.75rem;
        color: #64748B;
    }

    .rag-neural-link {
        stroke-dasharray: 4 3;
        animation: neuralSignalFlow 1.4s linear infinite;
    }

    .rag-neural-node {
        transform-box: fill-box;
        transform-origin: center;
        animation: neuralNodePulse 1.6s ease-in-out infinite;
    }

    .rag-neural-node-b {
        animation-delay: 0.3s;
    }

    .rag-neural-node-c {
        animation-delay: 0.6s;
    }

    @keyframes neuralSignalFlow {
        to {
            stroke-dashoffset: -14;
        }
    }

    @keyframes neuralNodePulse {
        0%, 100% {
            transform: scale(0.92);
            opacity: 0.72;
        }
        50% {
            transform: scale(1.18);
            opacity: 1;
        }
    }

    /* Smooth source citations expand/collapse transitions (glassmorphism) */
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.72) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(226, 232, 240, 0.85) !important;
        border-radius: 12px !important;
        transition: border-color 0.22s ease, box-shadow 0.22s ease, transform 0.2s ease !important;
    }

    [data-testid="stExpander"]:hover {
        border-color: rgba(79, 110, 247, 0.4) !important;
        box-shadow: 0 4px 14px rgba(79, 110, 247, 0.08) !important;
        transform: translateY(-1px);
    }

    [data-testid="stExpander"] summary svg {
        transition: transform 0.24s ease !important;
    }

    [data-testid="stExpanderDetails"] {
        animation: expanderReveal 0.26s ease-out both;
    }

    @keyframes expanderReveal {
        0% {
            opacity: 0;
            transform: translateY(-4px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Animated PDF upload/processing progress bar */
    [data-testid="stProgress"] > div > div > div {
        background: linear-gradient(90deg, #4F6EF7 0%, #8B5CF6 35%, #22D3EE 70%, #4F6EF7 100%) !important;
        background-size: 200% 100% !important;
        animation: progressShimmer 1.8s linear infinite !important;
        transition: width 0.3s ease !important;
    }

    @keyframes progressShimmer {
        0% {
            background-position: 200% 0%;
        }
        100% {
            background-position: 0% 0%;
        }
    }

    .staged-banner {
        animation: messageFadeSlideIn 0.28s ease-out both;
    }

    .source-snippet {
        background: rgba(248, 250, 252, 0.85);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(226, 232, 240, 0.75);
        border-left: 3px solid var(--accent);
        padding: 0.65rem 0.85rem;
        border-radius: 8px;
        font-size: 0.84rem;
        color: var(--text-primary);
        margin-bottom: 0.6rem;
        white-space: pre-wrap;
        transition: transform 0.16s ease, box-shadow 0.16s ease;
    }

    .source-snippet:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }

    /* Bottom chat input card with animated gradient border on focus */
    [data-testid="stBottom"] {
        background: linear-gradient(180deg, rgba(245, 247, 251, 0) 0%, rgba(245, 247, 251, 0.92) 30%, #F5F7FB 100%);
        padding-bottom: 0.75rem;
    }

    [data-testid="stBottom"] > div {
        max-width: 900px;
        margin: 0 auto;
    }

    @keyframes inputBorderFlow {
        0%, 100% {
            background-position: 0% 50%, 0% 50%;
        }
        50% {
            background-position: 0% 50%, 100% 50%;
        }
    }

    [data-testid="stChatInput"] {
        background: var(--bg-surface) !important;
        border: 1.5px solid #DFE4EF !important;
        border-radius: 20px !important;
        box-shadow: 0 12px 32px rgba(79, 110, 247, 0.08), 0 2px 8px rgba(15, 23, 42, 0.04) !important;
        padding: 0.35rem 0.5rem !important;
        transition: box-shadow 0.25s ease, border-color 0.25s ease, transform 0.2s ease !important;
    }

    [data-testid="stChatInput"]:hover {
        border-color: rgba(129, 140, 248, 0.55) !important;
        box-shadow: 0 14px 36px rgba(79, 110, 247, 0.12), 0 2px 10px rgba(15, 23, 42, 0.05) !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border: 1.5px solid transparent !important;
        background:
            linear-gradient(#FFFFFF, #FFFFFF) padding-box,
            linear-gradient(120deg, #6366F1, #A855F7, #22D3EE, #4F6EF7) border-box !important;
        background-size: 100% 100%, 220% 220% !important;
        animation: inputBorderFlow 4s ease infinite;
        box-shadow: 0 14px 36px rgba(79, 110, 247, 0.16), 0 0 0 3px rgba(99, 102, 241, 0.12) !important;
    }

    [data-testid="stChatInput"]:has([data-testid="stChatInputFileUploadButton"]:hover) {
        border-color: rgba(34, 211, 238, 0.6) !important;
        box-shadow: 0 12px 34px rgba(34, 211, 238, 0.14), 0 0 0 2px rgba(79, 110, 247, 0.12) !important;
    }

    [data-testid="stChatInputSubmitButton"] button {
        border-radius: 12px !important;
        transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.16s ease, box-shadow 0.16s ease !important;
    }

    [data-testid="stChatInputSubmitButton"] button:not(:disabled):hover {
        transform: translateY(-1px) scale(1.06) !important;
        box-shadow: 0 4px 12px rgba(79, 110, 247, 0.28) !important;
    }

    [data-testid="stChatInputSubmitButton"] button:not(:disabled):active {
        transform: scale(0.95) !important;
    }

    /* Primary & secondary buttons polish */
    .stButton > button[kind="primary"] {
        background-color: var(--accent);
        border: none;
        border-radius: 12px;
        font-weight: 600;
    }

    .stButton > button[kind="secondary"] {
        border-radius: 11px;
        border-color: var(--border-soft);
    }

    /* Hide sidebar collapse chrome clutter softly while keeping toggle functional */
    [data-testid="stSidebarCollapseButton"] {
        color: var(--text-secondary);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BRAND_LOGO_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="24" height="24" rx="7" fill="url(#grokRagGrad)"/>'
    '<path d="M7.5 8.5C9 7 11.2 7.2 12 9.2C12.8 7.2 15 7 16.5 8.5C17.8 9.8 17.4 12.1 15.6 13.1L12 16.8L8.4 13.1C6.6 12.1 6.2 9.8 7.5 8.5Z" fill="white"/>'
    '<defs><linearGradient id="grokRagGrad" x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#8B5CF6"/><stop offset="0.52" stop-color="#3B82F6"/><stop offset="1" stop-color="#06B6D4"/>'
    '</linearGradient></defs></svg>'
)


def _init_session_state(settings: Settings) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = settings.xai_model
    if "_env_model" not in st.session_state:
        st.session_state._env_model = settings.xai_model
    if "temperature" not in st.session_state:
        st.session_state.temperature = settings.xai_temperature
    if "chunk_size" not in st.session_state:
        st.session_state.chunk_size = settings.chunk_size
    if "chunk_overlap" not in st.session_state:
        st.session_state.chunk_overlap = min(settings.chunk_overlap, settings.chunk_size - 50)
    if "top_k" not in st.session_state:
        st.session_state.top_k = settings.top_k
    if "search_type" not in st.session_state:
        st.session_state.search_type = "hybrid"
    if "use_reranker" not in st.session_state:
        st.session_state.use_reranker = False
    if "streaming_enabled" not in st.session_state:
        st.session_state.streaming_enabled = True
    if "filter_sources" not in st.session_state:
        st.session_state.filter_sources = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "available_models" not in st.session_state:
        st.session_state.available_models = list(SUPPORTED_GROK_MODELS)
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "sidebar_tab" not in st.session_state:
        st.session_state.sidebar_tab = "Home"
    if "sidebar_search" not in st.session_state:
        st.session_state.sidebar_search = ""
    if "conversations" not in st.session_state:
        st.session_state.conversations = _load_conversations(_history_file_path(settings))
    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = uuid.uuid4().hex[:12]
    st.session_state.setdefault("staged_pdfs", {})
    st.session_state.setdefault("upload_feedback", [])
    st.session_state.setdefault("animation_state", "idle")


VALID_ANIMATION_STATES = frozenset(
    {"idle", "question_submitted", "retrieving", "generating", "completed", "error"}
)


def _set_animation_state(state: str) -> None:
    """Update the centralized UI animation state safely."""
    st.session_state["animation_state"] = state if state in VALID_ANIMATION_STATES else "idle"


def _render_copy_button(text: str, key_suffix: str) -> None:
    """Render a compact glassmorphic copy-answer button with smooth clipboard feedback."""
    if not text:
        return
    payload_json = json.dumps(text)
    safe_btn_id = f"copy_btn_{key_suffix}"
    html = f"""
    <div style="display:flex;justify-content:flex-end;margin-top:2px;">
      <button id="{safe_btn_id}" type="button" style="
        font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        font-size: 12px;
        font-weight: 500;
        color: #475569;
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(226, 232, 240, 0.9);
        border-radius: 999px;
        padding: 4px 11px;
        cursor: pointer;
        transition: all 0.18s ease;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
      ">Copy answer</button>
    </div>
    <script>
      (function() {{
        const btn = document.getElementById({json.dumps(safe_btn_id)});
        if (!btn) return;
        const text = {payload_json};
        btn.addEventListener('mouseenter', () => {{
          btn.style.borderColor = '#818CF8';
          btn.style.color = '#4F6EF7';
          btn.style.transform = 'translateY(-1px)';
        }});
        btn.addEventListener('mouseleave', () => {{
          if (!btn.dataset.copied) {{
            btn.style.borderColor = 'rgba(226, 232, 240, 0.9)';
            btn.style.color = '#475569';
          }}
          btn.style.transform = 'translateY(0)';
        }});
        btn.addEventListener('click', async () => {{
          try {{
            await navigator.clipboard.writeText(text);
            btn.dataset.copied = '1';
            btn.textContent = '✓ Copied';
            btn.style.background = '#ECFDF5';
            btn.style.borderColor = '#6EE7B7';
            btn.style.color = '#047857';
            setTimeout(() => {{
              delete btn.dataset.copied;
              btn.textContent = 'Copy answer';
              btn.style.background = 'rgba(255, 255, 255, 0.78)';
              btn.style.borderColor = 'rgba(226, 232, 240, 0.9)';
              btn.style.color = '#475569';
            }}, 1800);
          }} catch (e) {{
            btn.textContent = 'Copy unavailable';
          }}
        }});
      }})();
    </script>
    """
    components.html(html, height=34)


def _get_vector_store(settings: Settings) -> VectorStoreManager | None:
    try:
        return VectorStoreManager(
            vectorstore_dir=settings.vectorstore_dir,
            embedding_model_name=settings.embedding_model,
        )
    except (VectorStoreError, EmbeddingError) as exc:
        st.error(f"Vector Store / Embedding Error: {exc}")
        return None


def _escape_html(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _time_greeting() -> str:
    hour = datetime.now().hour
    if hour < 12:
        return "Good Morning"
    if hour < 17:
        return "Good Afternoon"
    return "Good Evening"


def _serialize_sources(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "source": chunk.source,
            "page_number": chunk.page_number,
            "score": chunk.score,
            "retrieval_method": chunk.retrieval_method,
            "snippet": chunk.snippet,
        }
        for chunk in chunks
    ]


def _render_sources(sources: list[dict[str, Any]], standalone_query: str = "") -> None:
    if not sources:
        return
    with st.expander(f"📚 Source Citations ({len(sources)} excerpt(s))", expanded=False):
        if standalone_query:
            st.caption(f"Search query used: `{standalone_query}`")
        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**{idx}. {src['source']}** — Page `{src['page_number']}` | "
                f"Similarity: `{src['score']:.2%}` | Method: `{src['retrieval_method']}`"
            )
            st.markdown(
                f"<div class='source-snippet'>{_escape_html(src['snippet'])}</div>",
                unsafe_allow_html=True,
            )


def _append_upload_feedback(level: str, message: str) -> None:
    """Safely append a notification message to session upload_feedback."""
    try:
        feedback_list = st.session_state.setdefault("upload_feedback", [])
        if not isinstance(feedback_list, list):
            feedback_list = []
            st.session_state["upload_feedback"] = feedback_list
        feedback_list.append((level, message))
    except Exception as exc:
        logger.warning("Could not record upload feedback message: %s", exc)


def _stage_uploaded_files(
    uploaded_files: list[Any],
    settings: Settings,
    vector_store: VectorStoreManager | None,
    *,
    feedback_in_sidebar: bool = True,
) -> int:
    """Validate and stage uploaded PDF files with live upload progress."""
    st.session_state.setdefault("staged_pdfs", {})
    st.session_state.setdefault("upload_feedback", [])
    if not uploaded_files:
        return 0

    container = st.sidebar if feedback_in_sidebar else st
    progress = container.progress(0, text="Uploading PDF...")
    total = len(uploaded_files)
    staged_count = 0

    for idx, uploaded in enumerate(uploaded_files, start=1):
        raw_name = getattr(uploaded, "name", f"document_{idx}.pdf")
        safe_name = sanitize_filename(raw_name)
        progress.progress((idx - 1) / total, text=f"Uploading PDF... ({safe_name}, {idx}/{total})")

        raw_bytes = uploaded.getvalue()
        file_hash = compute_file_hash(raw_bytes)
        is_valid, err_msg = validate_pdf_bytes(
            raw_bytes,
            raw_name,
            max_size_mb=settings.max_upload_size_mb,
        )

        if not is_valid:
            key = f"invalid_{file_hash[:16]}_{idx}"
            st.session_state.staged_pdfs[key] = {
                "file_hash": key,
                "filename": raw_name,
                "file_size_bytes": len(raw_bytes),
                "raw_bytes": None,
                "status": "Invalid PDF",
                "error": err_msg,
            }
            _append_upload_feedback("error", err_msg)
            staged_count += 1
            continue

        if vector_store is not None and vector_store.is_duplicate(file_hash):
            st.session_state.staged_pdfs[file_hash] = {
                "file_hash": file_hash,
                "filename": safe_name,
                "file_size_bytes": len(raw_bytes),
                "raw_bytes": None,
                "status": "Duplicate (already indexed)",
                "error": "",
            }
            _append_upload_feedback(
                "info",
                f"Skipped duplicate PDF: **{safe_name}** (already processed in FAISS).",
            )
            staged_count += 1
            continue

        st.session_state.staged_pdfs[file_hash] = {
            "file_hash": file_hash,
            "filename": safe_name,
            "file_size_bytes": len(raw_bytes),
            "raw_bytes": raw_bytes,
            "status": "Uploaded · Ready to process",
            "error": "",
        }
        staged_count += 1

    progress.progress(1.0, text=f"Uploaded {total} file(s).")
    return staged_count


def _process_staged_pdfs(
    settings: Settings,
    vector_store: VectorStoreManager,
    chunk_size: int,
    chunk_overlap: int,
    *,
    auto_rerun: bool = True,
    feedback_in_sidebar: bool = True,
) -> tuple[int, int]:
    """Process all pending staged PDFs into PyPDFLoader -> Chunks -> Hugging Face -> FAISS."""
    st.session_state.setdefault("staged_pdfs", {})
    st.session_state.setdefault("upload_feedback", [])

    pending_items = [
        item
        for item in st.session_state.staged_pdfs.values()
        if item.get("status") == "Uploaded · Ready to process" and item.get("raw_bytes") is not None
    ]
    if not pending_items:
        return 0, 0

    feedback = st.sidebar if feedback_in_sidebar else st
    progress = feedback.progress(0, text="Starting document processing...")
    total = len(pending_items)
    processed_count = 0
    skipped_count = 0

    for idx, item in enumerate(pending_items, start=1):
        filename = item.get("filename", f"document_{idx}.pdf")
        raw_bytes = item.get("raw_bytes")
        item_key = item.get("file_hash")
        base_ratio = (idx - 1) / total
        step_span = 1.0 / total
        progress.progress(base_ratio, text=f"Uploading PDF... ({filename})")

        saved_path: Path | None = None
        loaded = None
        try:
            if not raw_bytes:
                raise PDFLoadError(f"No uploaded file bytes found for '{filename}'.")

            saved_path, safe_name, file_hash = save_pdf_bytes(
                data=raw_bytes,
                original_filename=filename,
                upload_dir=settings.upload_dir,
                max_size_mb=settings.max_upload_size_mb,
            )

            if vector_store.is_duplicate(file_hash):
                skipped_count += 1
                if item_key is not None:
                    staged_entry = st.session_state.staged_pdfs.get(item_key)
                    if staged_entry is not None:
                        staged_entry["status"] = "Duplicate (already indexed)"
                        staged_entry["raw_bytes"] = None
                _append_upload_feedback(
                    "info",
                    f"Skipped duplicate PDF: **{safe_name}** (already indexed).",
                )
                continue

            progress.progress(
                base_ratio + step_span * 0.25,
                text=f"Extracting text... ({safe_name})",
            )
            loaded = load_pdf_file(
                file_path=saved_path,
                original_filename=safe_name,
                file_hash=file_hash,
            )
            for warn in loaded.warnings:
                _append_upload_feedback("warning", warn)

            progress.progress(
                base_ratio + step_span * 0.5,
                text=f"Creating document chunks... ({safe_name})",
            )
            chunks = split_documents(
                loaded.documents,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            progress.progress(
                base_ratio + step_span * 0.75,
                text=f"Generating embeddings & updating FAISS index... ({safe_name})",
            )
            added_chunks = vector_store.add_documents(
                chunks=chunks,
                file_hash=loaded.file_hash,
                filename=loaded.filename,
                file_path=str(loaded.file_path),
                page_count=loaded.page_count,
                file_size_bytes=loaded.file_size_bytes,
            )
            processed_count += 1
            progress.progress(
                base_ratio + step_span,
                text=f"Document ready! ({loaded.filename})",
            )
            _append_upload_feedback(
                "success",
                f"Document ready! Processed **{loaded.filename}** ({loaded.extracted_pages} page(s), {added_chunks} chunks).",
            )
            if item_key is not None:
                st.session_state.staged_pdfs.pop(item_key, None)

        except (EmptyPDFError, ScannedPDFError, PDFLoadError, TextSplittingError, VectorStoreError) as exc:
            if saved_path is not None and not vector_store.get_document_by_hash(
                loaded.file_hash if loaded is not None else ""
            ):
                remove_uploaded_file(saved_path)
            if item_key is not None:
                staged_entry = st.session_state.staged_pdfs.get(item_key)
                if staged_entry is not None:
                    staged_entry["status"] = "Processing Error"
                    staged_entry["error"] = str(exc)
                    staged_entry["raw_bytes"] = None
            _append_upload_feedback("error", f"{filename}: {exc}")
        except Exception as exc:
            logger.exception("Unexpected error processing PDF '%s': %s", filename, exc)
            if saved_path is not None:
                remove_uploaded_file(saved_path)
            if item_key is not None:
                staged_entry = st.session_state.staged_pdfs.get(item_key)
                if staged_entry is not None:
                    staged_entry["status"] = "Processing Error"
                    staged_entry["error"] = "Unexpected error while processing PDF."
                    staged_entry["raw_bytes"] = None
            _append_upload_feedback("error", f"Unexpected error while processing '{filename}'.")

    progress.progress(1.0, text="Completed document processing.")
    if auto_rerun and (processed_count > 0 or skipped_count > 0 or len(pending_items) > 0):
        st.session_state.uploader_key += 1
        st.rerun()

    return processed_count, skipped_count


def _process_uploaded_pdfs(
    uploaded_files: list[Any],
    settings: Settings,
    vector_store: VectorStoreManager,
    chunk_size: int,
    chunk_overlap: int,
    *,
    auto_rerun: bool = True,
    feedback_in_sidebar: bool = True,
) -> tuple[int, int]:
    """Stage uploaded PDFs and immediately process them into FAISS."""
    _stage_uploaded_files(
        uploaded_files=uploaded_files,
        settings=settings,
        vector_store=vector_store,
        feedback_in_sidebar=feedback_in_sidebar,
    )
    return _process_staged_pdfs(
        settings=settings,
        vector_store=vector_store,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        auto_rerun=auto_rerun,
        feedback_in_sidebar=feedback_in_sidebar,
    )


def _render_sidebar_nav_button(label: str, tab_name: str, key: str, icon_cls: str = "") -> None:
    is_active = st.session_state.sidebar_tab == tab_name
    cls = "nav-btn nav-btn-active" if is_active else "nav-btn nav-btn-inactive"
    if icon_cls:
        cls = f"{cls} {icon_cls}"
    st.markdown(f"<div class='{cls}' aria-hidden='true'></div>", unsafe_allow_html=True)
    if st.button(label, key=key, use_container_width=True):
        st.session_state.sidebar_tab = tab_name
        st.rerun()


def _status_badge_html(status: str) -> str:
    lower = status.lower()
    if "processed" in lower:
        cls = "status-processed"
    elif "duplicate" in lower:
        cls = "status-duplicate"
    elif "error" in lower or "invalid" in lower:
        cls = "status-error"
    else:
        cls = "status-pending"
    return f"<span class='status-badge {cls}'>{_escape_html(status)}</span>"


def _render_staged_pdfs_list(
    *,
    key_prefix: str,
    search_query: str = "",
) -> int:
    """Render staged/uploaded PDFs with filename, file size, upload status, and Remove button."""
    items = list(st.session_state.staged_pdfs.values())
    if search_query:
        q = search_query.lower()
        items = [item for item in items if q in item["filename"].lower()]

    if not items:
        return 0

    pending_count = 0
    for item in items:
        if item.get("status") == "Uploaded · Ready to process":
            pending_count += 1
        col_info, col_del = st.columns([5, 1])
        with col_info:
            error_note = (
                f"<div class='doc-card-meta' style='color:#B91C1C'>{_escape_html(item['error'])}</div>"
                if item.get("error")
                else ""
            )
            st.markdown(
                f"<div class='doc-card'><strong>{_escape_html(item['filename'])}</strong>"
                f"<div class='doc-card-meta'>{format_file_size(item.get('file_size_bytes', 0))}</div>"
                f"{_status_badge_html(item.get('status', 'Uploaded'))}{error_note}</div>",
                unsafe_allow_html=True,
            )
        with col_del:
            if st.button(
                "✕",
                key=f"{key_prefix}_rm_{item['file_hash']}",
                help=f"Remove {item['filename']}",
            ):
                st.session_state.staged_pdfs.pop(item["file_hash"], None)
                st.rerun()
    return pending_count


def _render_indexed_docs_list(
    vector_store: VectorStoreManager | None,
    search_query: str = "",
    key_prefix: str = "idx",
) -> None:
    if vector_store is None:
        return
    indexed_docs = vector_store.list_documents()
    if search_query:
        q = search_query.lower()
        indexed_docs = [d for d in indexed_docs if q in d["filename"].lower()]

    if not indexed_docs:
        st.caption("No matching PDFs processed yet." if search_query else "No PDFs processed yet.")
        return

    for doc in indexed_docs:
        col_info, col_del = st.columns([5, 1])
        with col_info:
            st.markdown(
                f"<div class='doc-card'><strong>{_escape_html(doc['filename'])}</strong>"
                f"<div class='doc-card-meta'>{doc.get('page_count', '?')} pages · "
                f"{doc.get('chunk_count', '?')} chunks · "
                f"{format_file_size(doc.get('file_size_bytes', 0))}</div>"
                f"{_status_badge_html('Processed')}</div>",
                unsafe_allow_html=True,
            )
        with col_del:
            if st.button(
                "✕",
                key=f"{key_prefix}_del_{doc['file_hash']}",
                help=f"Remove {doc['filename']}",
            ):
                try:
                    vector_store.remove_document(doc["file_hash"], delete_uploaded_pdf=True)
                    st.rerun()
                except VectorStoreError as exc:
                    st.error(str(exc))


def _reload_env_into_session() -> Settings:
    """Reload .env via python-dotenv and sync model/temperature defaults in session state."""
    reloaded = get_settings(reload_env=True)
    st.session_state.selected_model = reloaded.xai_model
    st.session_state.temperature = reloaded.xai_temperature
    return reloaded


def _render_api_and_retrieval_settings(
    settings: Settings,
    vector_store: VectorStoreManager | None,
) -> None:
    st.markdown("<div class='sidebar-section-label'>Groq API</div>", unsafe_allow_html=True)
    key_status = mask_api_key_status(settings.xai_api_key)
    if settings.is_api_key_configured:
        st.success(f"API Connection: {key_status}")
    else:
        st.warning("API Connection: Not configured — set `GROQ_API_KEY` in `.env`")

    custom_model = st.text_input(
        "Custom Model Override",
        value="",
        placeholder="e.g. openai/gpt-oss-120b",
        key="sidebar_custom_model",
    ).strip()
    if custom_model:
        st.session_state.selected_model = custom_model

    st.session_state.temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(st.session_state.temperature),
        step=0.05,
        help="Lower values keep answers more factual and deterministic.",
    )

    col_reload, col_models = st.columns(2)
    with col_reload:
        if st.button("Reload .env", key="sidebar_reload_env", use_container_width=True):
            _reload_env_into_session()
            st.rerun()
    with col_models:
        if st.button(
            "Fetch Models",
            use_container_width=True,
            disabled=not settings.is_api_key_configured,
        ):
            try:
                live_models = list_available_grok_models(settings)
                if live_models:
                    st.session_state.available_models = live_models
                    st.success(f"Loaded {len(live_models)} model(s).")
                    st.rerun()
            except GrokAPIError as exc:
                st.error(str(exc))

    st.caption(f"Model: `{st.session_state.selected_model}` · Endpoint: `{settings.xai_base_url}`")

    st.markdown("<div class='sidebar-section-label'>Retrieval & Chunking</div>", unsafe_allow_html=True)
    st.session_state.top_k = st.slider(
        "Top-K Chunks",
        min_value=1,
        max_value=12,
        value=int(st.session_state.top_k),
    )
    st.session_state.chunk_size = st.slider(
        "Chunk Size (chars)",
        min_value=200,
        max_value=2500,
        value=int(st.session_state.chunk_size),
        step=100,
        help="Applies to newly processed PDFs.",
    )
    max_overlap = max(0, st.session_state.chunk_size - 50)
    st.session_state.chunk_overlap = st.slider(
        "Chunk Overlap (chars)",
        min_value=0,
        max_value=min(500, max_overlap),
        value=min(int(st.session_state.chunk_overlap), min(500, max_overlap)),
        step=25,
        help="Applies to newly processed PDFs.",
    )

    mode_label = st.radio(
        "Search Strategy",
        options=["Hybrid (FAISS + BM25)", "FAISS Similarity"],
        index=0 if st.session_state.search_type == "hybrid" else 1,
    )
    st.session_state.search_type = "hybrid" if mode_label.startswith("Hybrid") else "similarity"

    st.session_state.use_reranker = st.checkbox(
        "Cross-Encoder Reranking",
        value=bool(st.session_state.use_reranker),
        help="Improves precision using a local cross-encoder model (~90 MB on first use).",
    )
    st.session_state.streaming_enabled = st.checkbox(
        "Stream Responses",
        value=bool(st.session_state.streaming_enabled),
    )

    if vector_store is not None:
        source_names = vector_store.list_source_names()
        if source_names:
            valid_defaults = [s for s in st.session_state.filter_sources if s in source_names]
            st.session_state.filter_sources = st.multiselect(
                "Filter by PDF",
                options=source_names,
                default=valid_defaults,
                help="Leave empty to search across all uploaded PDFs.",
            )


def _get_pdf_counts(vector_store: VectorStoreManager | None) -> tuple[int, int]:
    """Return (uploaded_total_count, processed_count) for status display."""
    processed_count = len(vector_store.list_documents()) if vector_store else 0
    pending_count = sum(
        1
        for item in st.session_state.staged_pdfs.values()
        if item.get("status") == "Uploaded · Ready to process"
    )
    return processed_count + pending_count, processed_count


def _history_file_path(settings: Settings) -> Path:
    """Return local JSON path for persisted chat conversations."""
    return settings.base_dir / "data" / "chat_history.json"


def _load_conversations(history_path: Path) -> dict[str, dict[str, Any]]:
    """Load persisted conversations from disk safely."""
    if not history_path.exists():
        return {}
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                str(cid): conv
                for cid, conv in raw.items()
                if isinstance(conv, dict) and isinstance(conv.get("messages"), list)
            }
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not load chat history from %s: %s", history_path.name, exc)
    return {}


def _save_conversations(history_path: Path, conversations: dict[str, dict[str, Any]]) -> None:
    """Persist conversations dictionary to disk safely."""
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(
            json.dumps(conversations, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Could not save chat history: %s", exc)


def _generate_conversation_title(first_question: str, max_len: int = 38) -> str:
    """Generate a concise conversation title from the first user prompt."""
    clean = " ".join((first_question or "").split()).strip()
    if not clean:
        return "New Conversation"
    if len(clean) <= max_len:
        return clean
    truncated = clean[: max_len - 1].rsplit(" ", 1)[0].strip()
    return f"{truncated or clean[: max_len - 1]}..."


def _classify_date_bucket(iso_ts: str | None, today_date: date | None = None) -> str:
    """Group an ISO timestamp into Today, Yesterday, Previous 7 Days, or Older."""
    ref_today = today_date or datetime.now().date()
    if not iso_ts:
        return "Today"
    try:
        msg_date = datetime.fromisoformat(iso_ts).date()
    except ValueError:
        return "Today"

    delta_days = (ref_today - msg_date).days
    if delta_days <= 0:
        return "Today"
    if delta_days == 1:
        return "Yesterday"
    if delta_days <= 7:
        return "Previous 7 Days"
    return "Older"


def _sync_active_conversation(settings: Settings) -> None:
    """Save or update the active session conversation and persist to disk."""
    messages = st.session_state.get("messages", [])
    if not messages:
        return

    conv_id = st.session_state.setdefault("active_conversation_id", uuid.uuid4().hex[:12])
    conversations: dict[str, dict[str, Any]] = st.session_state.setdefault("conversations", {})

    first_user_msg = next(
        (m["content"] for m in messages if m.get("role") == "user" and m.get("content")),
        "New Conversation",
    )
    now_iso = datetime.now().isoformat()
    existing = conversations.get(conv_id, {})
    created_at = existing.get("created_at") or messages[0].get("ts") or now_iso
    title = existing.get("title") or _generate_conversation_title(first_user_msg)

    conversations[conv_id] = {
        "id": conv_id,
        "title": title,
        "created_at": created_at,
        "updated_at": now_iso,
        "messages": list(messages),
    }
    _save_conversations(_history_file_path(settings), conversations)


def _start_new_conversation() -> None:
    """Start a fresh empty conversation while keeping saved conversations intact."""
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.active_conversation_id = uuid.uuid4().hex[:12]
    st.session_state.sidebar_tab = "Home"


def _open_conversation(conv_id: str) -> None:
    """Load a saved conversation into the main chat view."""
    conversations: dict[str, dict[str, Any]] = st.session_state.get("conversations", {})
    conv = conversations.get(conv_id)
    if not conv:
        return
    st.session_state.active_conversation_id = conv_id
    st.session_state.messages = list(conv.get("messages", []))
    st.session_state.pending_prompt = None
    st.session_state.sidebar_tab = "Home"


def _delete_conversation(conv_id: str, settings: Settings) -> None:
    """Delete a saved conversation and persist updated history."""
    conversations: dict[str, dict[str, Any]] = st.session_state.get("conversations", {})
    if conv_id in conversations:
        conversations.pop(conv_id, None)
        _save_conversations(_history_file_path(settings), conversations)
    if st.session_state.get("active_conversation_id") == conv_id:
        _start_new_conversation()


def _render_grouped_history(settings: Settings, search_query: str = "") -> None:
    """Render saved conversations grouped by date with independent scroll, open, and delete."""
    conversations: dict[str, dict[str, Any]] = st.session_state.get("conversations", {})
    if not conversations:
        return

    ordered = sorted(
        conversations.values(),
        key=lambda c: c.get("updated_at", ""),
        reverse=True,
    )
    if search_query:
        q = search_query.lower()
        ordered = [
            conv
            for conv in ordered
            if q in (conv.get("title") or "").lower()
            or any(q in (m.get("content") or "").lower() for m in conv.get("messages", []))
        ]

    if not ordered:
        st.caption("No matching chats.")
        return

    today_date = datetime.now().date()
    bucket_order = ("Today", "Yesterday", "Previous 7 Days", "Older")
    groups: dict[str, list[dict[str, Any]]] = {label: [] for label in bucket_order}

    for conv in ordered:
        bucket = _classify_date_bucket(conv.get("updated_at") or conv.get("created_at"), today_date)
        groups[bucket].append(conv)

    active_id = st.session_state.get("active_conversation_id")
    with st.container(key="sidebar_history_scroll", border=False):
        for label in bucket_order:
            items = groups[label]
            if not items:
                continue
            st.markdown(f"<div class='sidebar-section-label'>{label}</div>", unsafe_allow_html=True)
            for conv in items:
                cid = conv["id"]
                title = conv.get("title") or "Untitled Chat"
                col_title, col_del = st.columns([6, 1])
                with col_title:
                    btn_cls = "history-btn history-btn-active" if cid == active_id else "history-btn"
                    st.markdown(f"<div class='{btn_cls}' aria-hidden='true'></div>", unsafe_allow_html=True)
                    if st.button(title, key=f"open_conv_{cid}", help=title, use_container_width=True):
                        _open_conversation(cid)
                        st.rerun()
                with col_del:
                    st.markdown("<div class='history-del-btn' aria-hidden='true'></div>", unsafe_allow_html=True)
                    if st.button("×", key=f"del_conv_{cid}", help="Delete conversation"):
                        _delete_conversation(cid, settings)
                        st.rerun()


def _render_sidebar(settings: Settings, vector_store: VectorStoreManager | None) -> None:
    with st.sidebar:
        col_brand, col_new, col_settings = st.columns([5, 1, 1])
        with col_brand:
            st.markdown(
                f'<div class="brand-row"><span class="brand-logo-orb">{BRAND_LOGO_SVG}</span>'
                '<span class="brand-name">Ishva AI</span></div>',
                unsafe_allow_html=True,
            )
        with col_new:
            if st.button("＋", key="sidebar_new_chat_icon", help="New Chat"):
                _start_new_conversation()
                st.rerun()
        with col_settings:
            if st.button("⚙", key="sidebar_settings_icon", help="Settings"):
                st.session_state.sidebar_tab = "Settings" if st.session_state.sidebar_tab != "Settings" else "Home"
                st.rerun()

        search_query = st.text_input(
            "Search",
            value=st.session_state.sidebar_search,
            placeholder="Search",
            label_visibility="collapsed",
            key="sidebar_search_input",
        ).strip()
        st.session_state.sidebar_search = search_query

        _render_sidebar_nav_button("Home", "Home", "nav_home", "nav-icon-home")
        _render_sidebar_nav_button("Explore", "Explore", "nav_explore", "nav-icon-explore")
        _render_sidebar_nav_button("Library", "Library", "nav_library", "nav-icon-library")
        _render_sidebar_nav_button("History", "History", "nav_history", "nav-icon-history")

        if st.session_state.sidebar_tab in ("Home", "History"):
            if st.session_state.sidebar_tab == "History":
                if st.button("＋ New Chat", key="history_new_chat_btn", use_container_width=True):
                    _start_new_conversation()
                    st.rerun()
            _render_grouped_history(settings=settings, search_query=search_query)

        elif st.session_state.sidebar_tab == "Explore":
            st.markdown("<div class='sidebar-section-label'>Quick Prompts</div>", unsafe_allow_html=True)
            explore_prompts = [
                "Summarize my admission PDF",
                "Explain important findings",
                "Extract dates and action items",
                "Give me a detailed document summary",
            ]
            for idx, q in enumerate(explore_prompts):
                if st.button(q, key=f"explore_q_{idx}", use_container_width=True):
                    _start_new_conversation()
                    st.session_state.pending_prompt = q
                    st.rerun()

        elif st.session_state.sidebar_tab == "Library":
            st.markdown("<div class='sidebar-section-label'>Knowledge Base</div>", unsafe_allow_html=True)
            if vector_store is not None:
                source_names = vector_store.list_source_names()
                if source_names:
                    valid_defaults = [s for s in st.session_state.filter_sources if s in source_names]
                    st.session_state.filter_sources = st.multiselect(
                        "Filter by PDF",
                        options=source_names,
                        default=valid_defaults,
                        help="Leave empty to search across all indexed PDFs.",
                    )
                    if st.button("Clear Knowledge Base", use_container_width=True):
                        vector_store.clear_all(delete_uploaded_pdfs=True)
                        st.session_state.staged_pdfs = {}
                        st.session_state.filter_sources = []
                        st.rerun()
                else:
                    st.caption("Attach PDFs in the chat input below.")

        else:
            if st.button("← Back", key="settings_back_btn", use_container_width=True):
                st.session_state.sidebar_tab = "Home"
                st.rerun()
            _render_api_and_retrieval_settings(settings, vector_store)


def _render_hero_and_suggestions(
    pipeline: RAGPipeline,
    vector_store: VectorStoreManager | None,
    settings: Settings,
) -> None:
    has_docs = vector_store.has_documents() if vector_store else False
    greeting = _time_greeting()
    subtitle_html = (
        ""
        if has_docs
        else '<p class="hero-subtitle">Attach a PDF using the attachment button below to build your local FAISS knowledge base.</p>'
    )

    anim_state = st.session_state.get("animation_state", "idle")
    st.markdown(
        f"""
        <div class="hero-wrap" data-anim-state="{_escape_html(anim_state)}">
            <div class="hero-orb"></div>
            <h1 class="hero-title">{greeting}, Welcome<br/>How Can I <span class="accent">Assist You Today?</span></h1>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if has_docs:
        suggestions = pipeline.get_suggested_questions()
        st.markdown("<div class='suggestion-wrap'>", unsafe_allow_html=True)
        cols = st.columns(2)
        for idx, suggestion in enumerate(suggestions):
            with cols[idx % 2]:
                if st.button(f"✦  {suggestion}", key=f"suggest_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = suggestion
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


def _build_neural_retrieval_html(
    title: str = "Searching your documents...",
    subtitle: str = "Retrieving relevant information...",
    anim_state: str = "retrieving",
) -> str:
    return (
        f'<div class="rag-neural-card" data-anim-state="{_escape_html(anim_state)}">'
        '<svg class="rag-neural-svg" width="54" height="32" viewBox="0 0 54 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<line class="rag-neural-link" x1="8" y1="7" x2="27" y2="5" stroke="#818CF8" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="8" y1="7" x2="27" y2="16" stroke="#A855F7" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="8" y1="16" x2="27" y2="5" stroke="#22D3EE" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="8" y1="16" x2="27" y2="27" stroke="#818CF8" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="8" y1="25" x2="27" y2="16" stroke="#22D3EE" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="8" y1="25" x2="27" y2="27" stroke="#A855F7" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="27" y1="5" x2="46" y2="11" stroke="#4F6EF7" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="27" y1="16" x2="46" y2="11" stroke="#22D3EE" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="27" y1="16" x2="46" y2="21" stroke="#A855F7" stroke-width="1.4"/>'
        '<line class="rag-neural-link" x1="27" y1="27" x2="46" y2="21" stroke="#4F6EF7" stroke-width="1.4"/>'
        '<circle class="rag-neural-node" cx="8" cy="7" r="3" fill="#6366F1"/>'
        '<circle class="rag-neural-node rag-neural-node-b" cx="8" cy="16" r="3" fill="#22D3EE"/>'
        '<circle class="rag-neural-node rag-neural-node-c" cx="8" cy="25" r="3" fill="#A855F7"/>'
        '<circle class="rag-neural-node rag-neural-node-b" cx="27" cy="5" r="3" fill="#818CF8"/>'
        '<circle class="rag-neural-node rag-neural-node-c" cx="27" cy="16" r="3.2" fill="#4F6EF7"/>'
        '<circle class="rag-neural-node" cx="27" cy="27" r="3" fill="#C084FC"/>'
        '<circle class="rag-neural-node rag-neural-node-c" cx="46" cy="11" r="3.4" fill="#22D3EE"/>'
        '<circle class="rag-neural-node rag-neural-node-b" cx="46" cy="21" r="3.4" fill="#4F6EF7"/>'
        '</svg>'
        '<div class="rag-neural-text">'
        f'<span class="rag-neural-title">{_escape_html(title)}</span>'
        f'<span class="rag-neural-sub">{_escape_html(subtitle)}</span>'
        '</div></div>'
    )


def _build_thinking_html(anim_state: str, stage_label: str) -> str:
    return (
        f'<div class="ai-thinking-card" data-anim-state="{_escape_html(anim_state)}">'
        '<div class="ai-thinking-row">'
        '<span>AI is thinking</span>'
        '<span class="ai-thinking-dots">'
        '<span class="ai-thinking-dot"></span>'
        '<span class="ai-thinking-dot"></span>'
        '<span class="ai-thinking-dot"></span>'
        '</span></div>'
        f'<span class="ai-thinking-stage">{_escape_html(stage_label)}</span>'
        '<div class="ai-thinking-bar"></div>'
        '</div>'
    )


def _handle_user_prompt(prompt: str, pipeline: RAGPipeline) -> None:
    clean_question = (prompt or "").strip()
    language = detect_language(clean_question)
    model_name = (st.session_state.selected_model or pipeline.settings.xai_model).strip()
    history_before_turn = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages
    ]

    _set_animation_state("question_submitted")
    st.session_state.messages.append(
        {"role": "user", "content": clean_question, "ts": datetime.now().isoformat()}
    )
    _sync_active_conversation(pipeline.settings)
    with st.chat_message("user"):
        st.markdown(clean_question)

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        stream_placeholder = st.empty()
        try:
            filter_sources = st.session_state.filter_sources or None
            has_docs = pipeline.retriever.vector_store.has_documents()

            if not has_docs:
                answer_text = _no_context_message(language, has_docs=False)
                chunks: list[RetrievedChunk] = []
                standalone_query = clean_question
                stream_placeholder.markdown(answer_text)
            else:
                # Stage 1: Question submitted -> Reading & contextualizing
                status_placeholder.markdown(
                    _build_thinking_html("question_submitted", "Reading your question..."),
                    unsafe_allow_html=True,
                )
                standalone_query = pipeline.contextualize_query(
                    question=clean_question,
                    chat_history=history_before_turn,
                    model_override=model_name,
                )

                # Stage 2: FAISS / Hybrid RAG retrieval
                _set_animation_state("retrieving")
                status_placeholder.markdown(
                    _build_neural_retrieval_html(
                        "Searching your documents...",
                        "Querying FAISS vector database...",
                        anim_state="retrieving",
                    ),
                    unsafe_allow_html=True,
                )
                chunks, warnings = pipeline.retriever.retrieve(
                    query=standalone_query,
                    top_k=st.session_state.top_k,
                    search_type=st.session_state.search_type,
                    use_reranker=st.session_state.use_reranker,
                    filter_sources=filter_sources,
                )
                for warn in warnings:
                    st.warning(warn)

                if not chunks:
                    status_placeholder.empty()
                    answer_text = _no_context_message(language, has_docs=True)
                    stream_placeholder.markdown(answer_text)
                else:
                    retrieved_sources = sorted({c.source for c in chunks})
                    source_preview = ", ".join(retrieved_sources[:3])
                    if len(retrieved_sources) > 3:
                        source_preview += f" (+{len(retrieved_sources) - 3} more)"

                    status_placeholder.markdown(
                        _build_neural_retrieval_html(
                            "Retrieving relevant information...",
                            f"Matched sources: {source_preview}",
                            anim_state="retrieving",
                        ),
                        unsafe_allow_html=True,
                    )

                    # Stage 3: Grok generation
                    _set_animation_state("generating")
                    status_placeholder.markdown(
                        _build_thinking_html("generating", "Generating your answer..."),
                        unsafe_allow_html=True,
                    )

                    history_messages = build_chat_history_messages(history_before_turn)
                    context_text = format_context(chunks)
                    llm = get_grok_llm(
                        pipeline.settings,
                        model_override=model_name,
                        temperature_override=st.session_state.temperature,
                        streaming=bool(st.session_state.streaming_enabled),
                    )
                    chain = QA_PROMPT | llm | StrOutputParser()

                    if st.session_state.streaming_enabled:
                        accumulated = ""
                        try:
                            for token in chain.stream(
                                {
                                    "context": context_text,
                                    "chat_history": history_messages,
                                    "question": clean_question,
                                }
                            ):
                                if not token:
                                    continue
                                if not accumulated:
                                    status_placeholder.markdown(
                                        '<span data-anim-state="generating"></span>',
                                        unsafe_allow_html=True,
                                    )
                                accumulated += token
                                stream_placeholder.markdown(f"{accumulated} ▌")
                        except GrokAPIError:
                            raise
                        except Exception as exc:
                            raise classify_llm_error(
                                exc, model_name=model_name, settings=pipeline.settings
                            ) from exc

                        status_placeholder.empty()
                        answer_text = accumulated.strip()
                        stream_placeholder.markdown(answer_text)
                    else:
                        try:
                            response_text = chain.invoke(
                                {
                                    "context": context_text,
                                    "chat_history": history_messages,
                                    "question": clean_question,
                                }
                            )
                        except GrokAPIError:
                            raise
                        except Exception as exc:
                            raise classify_llm_error(
                                exc, model_name=model_name, settings=pipeline.settings
                            ) from exc
                        status_placeholder.empty()
                        answer_text = (response_text or "").strip()
                        stream_placeholder.markdown(answer_text)

            serialized_sources = _serialize_sources(chunks)
            _render_sources(serialized_sources, standalone_query=standalone_query)
            _render_copy_button(answer_text, key_suffix=f"live_{len(st.session_state.messages)}")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": serialized_sources,
                    "standalone_query": standalone_query,
                }
            )
            _sync_active_conversation(pipeline.settings)
            _set_animation_state("idle")
            st.rerun()

        except GrokAPIError as exc:
            status_placeholder.empty()
            _set_animation_state("error")
            msg = str(exc)
            st.error(msg if msg.lower().startswith("groq api") else f"Groq API Error: {msg}")
            _set_animation_state("idle")
        except VectorStoreError as exc:
            status_placeholder.empty()
            _set_animation_state("error")
            st.error(f"Vector Store Error: {exc}")
            _set_animation_state("idle")
        except Exception as exc:
            status_placeholder.empty()
            _set_animation_state("error")
            logger.exception("Unhandled error during chat response: %s", exc)
            st.error("An unexpected error occurred while answering your question. Please try again.")
            _set_animation_state("idle")


def _render_upload_feedback() -> None:
    """Display and clear any queued upload/processing notifications."""
    feedback_items = list(st.session_state.setdefault("upload_feedback", []))
    if not feedback_items:
        return
    st.session_state["upload_feedback"] = []
    for level, message in feedback_items:
        if level == "success":
            st.success(message)
        elif level == "warning":
            st.warning(message)
        elif level == "error":
            st.error(message)
        else:
            st.info(message)


def _render_main_staged_panel(
    settings: Settings,
    vector_store: VectorStoreManager,
) -> None:
    """Show uploaded PDFs waiting to be processed in the main area with a Process Documents action."""
    if not st.session_state.staged_pdfs:
        return

    with st.container():
        st.markdown(
            "<div class='staged-banner'><strong>📄 Uploaded PDFs</strong>"
            "<div class='doc-card-meta'>Review your uploaded files and click <strong>Process Documents</strong> to build/update the FAISS knowledge base.</div></div>",
            unsafe_allow_html=True,
        )
        pending_count = _render_staged_pdfs_list(key_prefix="main_staged")
        if st.button(
            "🚀 Process Documents",
            type="primary",
            disabled=pending_count == 0,
            key="process_main_btn",
        ):
            _process_staged_pdfs(
                settings=settings,
                vector_store=vector_store,
                chunk_size=st.session_state.chunk_size,
                chunk_overlap=st.session_state.chunk_overlap,
                auto_rerun=True,
                feedback_in_sidebar=False,
            )


def main() -> None:
    settings = get_settings(reload_env=True)
    _init_session_state(settings)
    current_model = (st.session_state.get("selected_model") or "").strip()
    prev_env_model = (st.session_state.get("_env_model") or "").strip()
    if settings.xai_model != prev_env_model:
        st.session_state._env_model = settings.xai_model
        if current_model == prev_env_model or not current_model:
            st.session_state.selected_model = settings.xai_model
            st.session_state.available_models = list(SUPPORTED_GROK_MODELS)
    elif (
        "api.groq.com" in (settings.xai_base_url or "").lower()
        and current_model.lower().startswith("grok-")
    ):
        st.session_state.selected_model = settings.xai_model
        st.session_state.available_models = list(SUPPORTED_GROK_MODELS)

    vector_store = _get_vector_store(settings)
    _render_sidebar(settings, vector_store)

    if vector_store is None:
        st.stop()

    _render_upload_feedback()

    retriever = HybridRetriever(
        vector_store=vector_store,
        reranker_model_name=settings.reranker_model,
    )
    pipeline = RAGPipeline(settings=settings, retriever=retriever)

    if not st.session_state.messages:
        _render_hero_and_suggestions(pipeline, vector_store, settings)

    _render_main_staged_panel(settings, vector_store)

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    _render_sources(msg["sources"], standalone_query=msg.get("standalone_query", ""))
                _render_copy_button(msg.get("content", ""), key_suffix=f"hist_{idx}")

    chat_submission = st.chat_input(
        "Initiate a query or ask a question about your PDFs (English or हिंदी)...",
        accept_file="multiple",
        file_type=["pdf"],
        max_upload_size=settings.max_upload_size_mb,
    )

    submitted_text = ""
    submitted_files: list[Any] = []
    if chat_submission is not None:
        if isinstance(chat_submission, str):
            submitted_text = chat_submission.strip()
        else:
            submitted_text = (getattr(chat_submission, "text", None) or chat_submission.get("text", "")).strip()
            submitted_files = list(getattr(chat_submission, "files", None) or chat_submission.get("files", []) or [])

    if submitted_files:
        if submitted_text:
            processed, skipped = _process_uploaded_pdfs(
                uploaded_files=submitted_files,
                settings=settings,
                vector_store=vector_store,
                chunk_size=st.session_state.chunk_size,
                chunk_overlap=st.session_state.chunk_overlap,
                auto_rerun=False,
                feedback_in_sidebar=False,
            )
            _render_upload_feedback()
            if processed > 0 or skipped > 0:
                retriever = HybridRetriever(
                    vector_store=vector_store,
                    reranker_model_name=settings.reranker_model,
                )
                pipeline = RAGPipeline(settings=settings, retriever=retriever)
        else:
            _stage_uploaded_files(
                uploaded_files=submitted_files,
                settings=settings,
                vector_store=vector_store,
                feedback_in_sidebar=False,
            )
            st.rerun()

    active_prompt = submitted_text or st.session_state.pop("pending_prompt", None)
    if active_prompt:
        _handle_user_prompt(active_prompt, pipeline)


if __name__ == "__main__":
    main()
