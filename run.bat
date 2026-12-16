@echo off
REM Windows: double-click or run from the VS Code terminal
if not exist .venv ( python -m venv .venv )
call .venv\Scripts\activate
pip install -r requirements.txt
if not exist .env ( copy .env.example .env )
streamlit run app.py
