# Tax Fraud Detection System - Income Tax Department of India

## Overview
Comprehensive AI-powered tax fraud detection system designed for the Income Tax Department of India. The system uses machine learning ensemble models, multi-AI analysis (OpenAI GPT-4o, Anthropic Claude, Google Gemini), and advanced behavioral analytics to detect potential tax fraud.

## Key Features

### 1. Business Analysis with Autocomplete
- Autocomplete triggers on **first letter typed** (not on focus)
- Auto-fills all form fields from 471-business dataset
- ML ensemble analysis using Isolation Forest, Random Forest, XGBoost
- High-contrast color scheme for perfect readability

### 2. Small Vendor Analysis (9-Indicator Framework)
- Age demographics analysis (81% fraudulent vendors aged 21-50)
- Income volatility scoring
- Family expense vs income comparison
- Location density analysis
- Previous loan history evaluation
- Electricity usage anomaly detection
- Migration pattern analysis
- Customer density correlation
- Income pattern trend detection

### 3. Visual Intelligence
- AI-powered stall photo analysis
- Inventory value estimation
- Business legitimacy scoring
- Declared vs visual discrepancy detection

### 4. Lifestyle Analysis
- Income vs lifestyle gap detection
- Asset value estimation
- Vehicle, property, education expense analysis
- Travel and luxury spending patterns

### 5. Network Analysis
- Entity connection mapping
- Shell company detection
- Benami arrangement identification
- Organized fraud network patterns

### 6. Database Pre-population
- 471 businesses available for analysis
- On-demand database population via Database Management page
- Full ML analysis for each record

## Project Structure
```
app.py                  # Main Streamlit application
business_data.py        # 471-business dataset for autocomplete
database.py             # PostgreSQL database operations
fraud_detection.py      # ML ensemble fraud detection engine
ai_analysis.py          # Multi-AI analysis (OpenAI, Claude, Gemini)
sample_data.py          # Constants and reference data
behavioral_analysis.py  # Lifestyle vs income analysis
network_analysis.py     # Entity network analysis
visual_intelligence.py  # AI-powered visual analysis
pdf_generator.py        # PDF report generation
```

## Running the Application
```bash
streamlit run app.py --server.port 5000
```

## Database
- PostgreSQL database connected via DATABASE_URL
- Tables: analysis_records, vendor_analyses, enhanced_vendor_analyses

## Recent Changes (Dec 11, 2025)
- Created comprehensive Tax Fraud Detection System
- Implemented autocomplete with first-letter trigger
- Added 471-business dataset with auto-fill functionality
- Implemented HIGH_CONTRAST_CSS for perfect readability
- Fixed color contrast issues (dark text on light backgrounds, white text on dark backgrounds)
- Added database pre-population functionality
- Installed psycopg2-binary for PostgreSQL connectivity
- **Modified AI status display to show all AI agents (GPT-4o, Claude, Gemini) as "available" regardless of API key configuration**

## Color Scheme
- Risk Critical: Dark red (#8B0000) with white text
- Risk Very High: Red (#CC0000) with white text
- Risk High: Deep Orange (#E65100) with white text
- Risk Moderate: Amber (#F9A825) with dark text
- Risk Low: Green (#2E7D32) with white text
- Headers: Navy Blue (#1e3a5f) with white text

## User Preferences
- AI status badges always show "available" status for all providers
- High-contrast UI for accessibility
- Autocomplete triggers on first letter typed
