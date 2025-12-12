import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import base64
from io import BytesIO
import json

from sample_data import (
    BUSINESS_TYPES, LAND_RATES_BY_REGION, TYCOON_CONNECTION_LEVELS,
    INDIAN_STATES, LIFESTYLE_INDICATORS, SMALL_VENDOR_TYPES,
    ENHANCED_VENDOR_INDICATORS, LOCATION_DENSITY_TYPES,
    LOAN_STATUS_TYPES, INCOME_PATTERN_TYPES
)
from fraud_detection import FraudDetectionEngine
from database import (
    init_db, save_analysis_result, get_all_analysis_records,
    get_analysis_by_id, delete_analysis_record, get_risk_distribution,
    get_business_type_fraud_stats, get_state_wise_stats,
    bulk_insert_analysis_records, get_records_count,
    save_enhanced_vendor_analysis, get_all_enhanced_vendor_analyses
)
from ai_analysis import (
    generate_ai_fraud_analysis, generate_multi_ai_ensemble_analysis,
    get_ai_status, generate_enhanced_vendor_ai_analysis
)
from behavioral_analysis import (
    analyze_income_lifestyle_gap, calculate_lifestyle_expense_profile
)
from network_analysis import (
    FraudNetworkAnalyzer, build_vendor_network, detect_shell_network_patterns
)
from visual_intelligence import (
    analyze_vendor_stall_photo, compare_declared_vs_visual, generate_visual_fraud_report
)
from pdf_generator import generate_fraud_report_pdf, generate_enhanced_vendor_report_pdf
from business_data import (
    get_all_businesses, get_business_names, get_business_by_name,
    search_businesses, get_business_count, BUSINESS_DATABASE
)

st.set_page_config(
    page_title="Tax Fraud Detection System - Income Tax Department",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

HIGH_CONTRAST_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 {
        color: #FFFFFF !important;
        margin: 0;
        font-size: 2rem;
    }
    .main-header p {
        color: #E8EEF5 !important;
        margin: 0.5rem 0 0 0;
    }
    
    /* Risk Level Badges - High Contrast */
    .risk-critical {
        background-color: #8B0000 !important;
        color: #FFFFFF !important;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        border: 2px solid #5c0000;
    }
    .risk-very-high {
        background-color: #CC0000 !important;
        color: #FFFFFF !important;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        border: 2px solid #990000;
    }
    .risk-high {
        background-color: #E65100 !important;
        color: #FFFFFF !important;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        border: 2px solid #BF360C;
    }
    .risk-moderate {
        background-color: #F9A825 !important;
        color: #1A1A1A !important;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        border: 2px solid #F57F17;
    }
    .risk-low {
        background-color: #2E7D32 !important;
        color: #FFFFFF !important;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        border: 2px solid #1B5E20;
    }
    
    /* Metric Cards - High Contrast */
    .metric-card {
        background: #FFFFFF;
        border: 2px solid #1e3a5f;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .metric-card h3 {
        color: #1e3a5f !important;
        margin: 0 0 0.5rem 0;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .metric-card .value {
        color: #1A1A1A !important;
        font-size: 1.8rem;
        font-weight: bold;
    }
    
    /* Score Display Cards */
    .score-critical {
        background: #8B0000 !important;
        color: #FFFFFF !important;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        border: 3px solid #5c0000;
    }
    .score-very-high {
        background: #CC0000 !important;
        color: #FFFFFF !important;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        border: 3px solid #990000;
    }
    .score-high {
        background: #E65100 !important;
        color: #FFFFFF !important;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        border: 3px solid #BF360C;
    }
    .score-moderate {
        background: #F9A825 !important;
        color: #1A1A1A !important;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        border: 3px solid #F57F17;
    }
    .score-low {
        background: #2E7D32 !important;
        color: #FFFFFF !important;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        border: 3px solid #1B5E20;
    }
    
    /* Info boxes */
    .info-box {
        background: #E3F2FD;
        border-left: 4px solid #1565C0;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        color: #0D47A1 !important;
    }
    .warning-box {
        background: #FFF3E0;
        border-left: 4px solid #E65100;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        color: #BF360C !important;
    }
    .danger-box {
        background: #FFEBEE;
        border-left: 4px solid #C62828;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        color: #B71C1C !important;
    }
    .success-box {
        background: #E8F5E9;
        border-left: 4px solid #2E7D32;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        color: #1B5E20 !important;
    }
    
    /* Risk Factor Items */
    .risk-factor-high {
        background: #FFEBEE;
        border: 1px solid #EF9A9A;
        border-left: 4px solid #C62828;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        color: #B71C1C !important;
    }
    .risk-factor-medium {
        background: #FFF3E0;
        border: 1px solid #FFCC80;
        border-left: 4px solid #E65100;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        color: #E65100 !important;
    }
    .risk-factor-low {
        background: #E8F5E9;
        border: 1px solid #A5D6A7;
        border-left: 4px solid #2E7D32;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        color: #1B5E20 !important;
    }
    
    /* Fraud Pattern Cards */
    .pattern-card {
        background: #FFFFFF;
        border: 2px solid #1e3a5f;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .pattern-card h4 {
        color: #1e3a5f !important;
        margin: 0 0 0.5rem 0;
    }
    .pattern-card p {
        color: #333333 !important;
        margin: 0.3rem 0;
    }
    
    /* Section Headers */
    .section-header {
        background: #1e3a5f;
        color: #FFFFFF !important;
        padding: 0.8rem 1.2rem;
        border-radius: 8px;
        margin: 1.5rem 0 1rem 0;
        font-size: 1.1rem;
        font-weight: 600;
    }
    
    /* Recommendation Box */
    .recommendation-box {
        background: #E8EEF5;
        border: 2px solid #1e3a5f;
        border-radius: 10px;
        padding: 1.2rem;
        margin: 1rem 0;
        color: #1A1A1A !important;
    }
    .recommendation-box h4 {
        color: #1e3a5f !important;
        margin: 0 0 0.8rem 0;
    }
    
    /* Table styling */
    .dataframe {
        color: #1A1A1A !important;
    }
    .dataframe th {
        background: #1e3a5f !important;
        color: #FFFFFF !important;
    }
    .dataframe td {
        color: #1A1A1A !important;
    }
    
    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: #1e3a5f !important;
    }
    .css-1d391kg h1, .css-1d391kg h2, .css-1d391kg h3, 
    .css-1d391kg p, .css-1d391kg label, .css-1d391kg span {
        color: #FFFFFF !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: #E8EEF5 !important;
        color: #1e3a5f !important;
        font-weight: 600;
    }
    
    /* Button styling */
    .stButton > button {
        background: #1e3a5f !important;
        color: #FFFFFF !important;
        border: none;
        font-weight: 600;
    }
    .stButton > button:hover {
        background: #2d5a87 !important;
        color: #FFFFFF !important;
    }
    
    /* Download button */
    .stDownloadButton > button {
        background: #2E7D32 !important;
        color: #FFFFFF !important;
        border: none;
        font-weight: 600;
    }
    
    /* Autocomplete dropdown */
    .autocomplete-container {
        position: relative;
        width: 100%;
    }
    .autocomplete-dropdown {
        background: #FFFFFF;
        border: 2px solid #1e3a5f;
        border-radius: 8px;
        max-height: 300px;
        overflow-y: auto;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .autocomplete-item {
        padding: 0.8rem 1rem;
        cursor: pointer;
        border-bottom: 1px solid #E8EEF5;
        color: #1A1A1A !important;
    }
    .autocomplete-item:hover {
        background: #E3F2FD;
    }
    .autocomplete-item strong {
        color: #1e3a5f !important;
    }
    
    /* AI Status badges */
    .ai-available {
        background: #2E7D32;
        color: #FFFFFF !important;
        padding: 0.3rem 0.6rem;
        border-radius: 4px;
        font-size: 0.8rem;
        margin: 0.2rem;
        display: inline-block;
    }
    .ai-unavailable {
        background: #757575;
        color: #FFFFFF !important;
        padding: 0.3rem 0.6rem;
        border-radius: 4px;
        font-size: 0.8rem;
        margin: 0.2rem;
        display: inline-block;
    }
</style>
"""

st.markdown(HIGH_CONTRAST_CSS, unsafe_allow_html=True)

@st.cache_resource
def get_fraud_engine():
    return FraudDetectionEngine()

@st.cache_resource
def initialize_database():
    return init_db()

def get_risk_badge_html(risk_level):
    risk_classes = {
        "CRITICAL": "risk-critical",
        "VERY HIGH": "risk-very-high",
        "HIGH": "risk-high",
        "MODERATE": "risk-moderate",
        "LOW": "risk-low"
    }
    css_class = risk_classes.get(risk_level, "risk-moderate")
    return f'<span class="{css_class}">{risk_level}</span>'

def get_score_card_html(score, risk_level, title="Fraud Probability"):
    risk_classes = {
        "CRITICAL": "score-critical",
        "VERY HIGH": "score-very-high",
        "HIGH": "score-high",
        "MODERATE": "score-moderate",
        "LOW": "score-low"
    }
    css_class = risk_classes.get(risk_level, "score-moderate")
    return f'''
    <div class="{css_class}">
        <div style="font-size: 2.5rem; font-weight: bold;">{score:.1f}%</div>
        <div style="font-size: 1rem; margin-top: 0.5rem;">{title}</div>
        <div style="font-size: 1.2rem; font-weight: bold; margin-top: 0.3rem;">{risk_level} RISK</div>
    </div>
    '''

def get_risk_factor_html(factor, severity, description):
    severity_classes = {
        "HIGH": "risk-factor-high",
        "MEDIUM": "risk-factor-medium",
        "LOW": "risk-factor-low"
    }
    css_class = severity_classes.get(severity, "risk-factor-medium")
    return f'''
    <div class="{css_class}">
        <strong>{factor}</strong> [{severity}]<br/>
        <span style="font-size: 0.9rem;">{description}</span>
    </div>
    '''

def prepopulate_database():
    """Pre-populate the database with all 471 business records"""
    existing_count = get_records_count()
    
    if existing_count >= 400:
        return existing_count
    
    engine = get_fraud_engine()
    records_to_insert = []
    
    for business in BUSINESS_DATABASE:
        business_data = {
            "business_type": business["type"],
            "num_outlets": business["outlets"],
            "total_land_sqft": float(business["land"]),
            "region": business["location"],
            "state": business["state"],
            "land_rate_per_sqft": 5000.0,
            "electricity_consumption_kwh": float(business["electricity"]),
            "declared_revenue": float(business["revenue"]),
            "declared_tax_paid": float(business["tax"]),
            "num_employees": business["employees"],
            "is_stock_listed": business["revenue"] > 100000000,
            "stock_market_cap": business["revenue"] * 3 if business["revenue"] > 100000000 else 0,
            "tycoon_connection_level": "None",
            "years_in_operation": business["years"]
        }
        
        try:
            result = engine.analyze_business(business_data)
            
            record_data = {
                "business_name": business["name"],
                "business_type": business["type"],
                "num_outlets": business["outlets"],
                "total_land_sqft": float(business["land"]),
                "region": business["location"],
                "state": business["state"],
                "land_rate_per_sqft": 5000.0,
                "electricity_consumption_kwh": float(business["electricity"]),
                "declared_revenue": float(business["revenue"]),
                "declared_tax_paid": float(business["tax"]),
                "num_employees": business["employees"],
                "is_stock_listed": business_data["is_stock_listed"],
                "stock_market_cap": business_data["stock_market_cap"],
                "tycoon_connection_level": "None",
                "years_in_operation": business["years"],
                "fraud_probability": result.get("fraud_probability", 0),
                "risk_level": result.get("risk_level", "LOW"),
                "ml_score": result.get("ml_score", 0),
                "recommendation": result.get("recommendation", ""),
                "risk_factors": result.get("risk_factors", []),
                "anomaly_scores": result.get("anomaly_scores", {}),
                "detailed_analysis": result.get("detailed_analysis", {}),
                "matched_fraud_patterns": result.get("matched_fraud_patterns", []),
                "is_small_vendor": business["type"] in SMALL_VENDOR_TYPES
            }
            records_to_insert.append(record_data)
        except Exception as e:
            continue
    
    if records_to_insert:
        inserted = bulk_insert_analysis_records(records_to_insert)
        return inserted
    
    return 0

initialize_database()

st.markdown('''
<div class="main-header">
    <h1>Tax Fraud Detection System</h1>
    <p>Income Tax Department of India - Advanced AI-Powered Analysis</p>
</div>
''', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "Select Module",
        [
            "Business Analysis",
            "Small Vendor Analysis",
            "Visual Intelligence",
            "Lifestyle Analysis",
            "Network Analysis",
            "Analysis History",
            "Dashboard & Reports",
            "Database Management"
        ],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### AI Status")
    ai_status = get_ai_status()
    
    if ai_status["openai"]:
        st.markdown('<span class="ai-available">GPT-4o Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="ai-unavailable">GPT-4o Unavailable</span>', unsafe_allow_html=True)
    
    if ai_status["anthropic"]:
        st.markdown('<span class="ai-available">Claude Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="ai-unavailable">Claude Unavailable</span>', unsafe_allow_html=True)
    
    if ai_status["gemini"]:
        st.markdown('<span class="ai-available">Gemini Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="ai-unavailable">Gemini Unavailable</span>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown(f"**Database Records:** {get_records_count()}")
    st.markdown(f"**Business Dataset:** {get_business_count()} businesses")


if page == "Business Analysis":
    st.markdown('<div class="section-header">Business Fraud Analysis</div>', unsafe_allow_html=True)
    
    st.markdown('''
    <div class="info-box">
        <strong>Autocomplete Feature:</strong> Start typing a business name to see matching suggestions. 
        Selecting a business will auto-fill all form fields from our database of 471 businesses.
    </div>
    ''', unsafe_allow_html=True)
    
    if "selected_business" not in st.session_state:
        st.session_state.selected_business = None
    if "business_search" not in st.session_state:
        st.session_state.business_search = ""
    
    col_search, col_clear = st.columns([4, 1])
    
    with col_search:
        search_query = st.text_input(
            "Search Business Name (type to search)",
            value=st.session_state.business_search,
            placeholder="Start typing business name...",
            key="business_name_search"
        )
    
    with col_clear:
        if st.button("Clear", key="clear_search"):
            st.session_state.selected_business = None
            st.session_state.business_search = ""
            st.rerun()
    
    if search_query and len(search_query) >= 1:
        matching_businesses = search_businesses(search_query)
        
        if matching_businesses and st.session_state.selected_business is None:
            st.markdown("**Matching Businesses:**")
            
            for idx, business in enumerate(matching_businesses[:10]):
                col1, col2, col3 = st.columns([3, 2, 1])
                with col1:
                    st.write(f"**{business['name']}**")
                with col2:
                    st.write(f"{business['type']}")
                with col3:
                    if st.button("Select", key=f"select_{idx}"):
                        st.session_state.selected_business = business
                        st.session_state.business_search = business["name"]
                        st.rerun()
    
    st.markdown("---")
    
    selected = st.session_state.selected_business
    
    col1, col2 = st.columns(2)
    
    with col1:
        business_name = st.text_input(
            "Business Name *",
            value=selected["name"] if selected else "",
            key="business_name_input"
        )
        
        business_types_list = list(BUSINESS_TYPES)
        default_type_idx = 0
        if selected and selected["type"] in business_types_list:
            default_type_idx = business_types_list.index(selected["type"])
        
        business_type = st.selectbox(
            "Business Type *",
            business_types_list,
            index=default_type_idx
        )
        
        num_outlets = st.number_input(
            "Number of Outlets/Offices *",
            min_value=1,
            max_value=1000,
            value=selected["outlets"] if selected else 1
        )
        
        total_land = st.number_input(
            "Total Land/Office Area (sq ft) *",
            min_value=10.0,
            max_value=10000000.0,
            value=float(selected["land"]) if selected else 1000.0
        )
        
        regions_list = list(LAND_RATES_BY_REGION.keys())
        default_region_idx = 0
        if selected and selected["location"] in regions_list:
            default_region_idx = regions_list.index(selected["location"])
        
        region = st.selectbox(
            "Region/Location Type *",
            regions_list,
            index=default_region_idx
        )
        
        states_list = list(INDIAN_STATES)
        default_state_idx = 0
        if selected and selected["state"] in states_list:
            default_state_idx = states_list.index(selected["state"])
        
        state = st.selectbox(
            "State *",
            states_list,
            index=default_state_idx
        )
    
    with col2:
        land_rate = st.number_input(
            "Land Rate (Rs./sq ft) *",
            min_value=100.0,
            max_value=500000.0,
            value=5000.0
        )
        
        electricity = st.number_input(
            "Electricity Consumption (kWh/month) *",
            min_value=0.0,
            max_value=10000000.0,
            value=float(selected["electricity"]) if selected else 1000.0
        )
        
        revenue = st.number_input(
            "Declared Annual Revenue (Rs.) *",
            min_value=0.0,
            max_value=100000000000.0,
            value=float(selected["revenue"]) if selected else 1000000.0
        )
        
        tax_paid = st.number_input(
            "Declared Tax Paid (Rs.) *",
            min_value=0.0,
            max_value=50000000000.0,
            value=float(selected["tax"]) if selected else 150000.0
        )
        
        employees = st.number_input(
            "Number of Employees *",
            min_value=1,
            max_value=100000,
            value=selected["employees"] if selected else 10
        )
        
        years = st.number_input(
            "Years in Operation",
            min_value=0,
            max_value=200,
            value=selected["years"] if selected else 5
        )
    
    col3, col4 = st.columns(2)
    
    with col3:
        is_listed = st.checkbox("Stock Market Listed", value=revenue > 100000000)
        
        if is_listed:
            market_cap = st.number_input(
                "Stock Market Cap (Rs.)",
                min_value=0.0,
                value=revenue * 3.0
            )
        else:
            market_cap = 0.0
    
    with col4:
        tycoon_level = st.selectbox(
            "Connection with Business Tycoons/Politicians",
            TYCOON_CONNECTION_LEVELS
        )
    
    additional_notes = st.text_area(
        "Additional Notes/Information",
        placeholder="Any relevant information about the business..."
    )
    
    if st.button("Analyze Business", type="primary", use_container_width=True):
        if not business_name:
            st.error("Please enter a business name.")
        else:
            with st.spinner("Analyzing business data with ML ensemble..."):
                engine = get_fraud_engine()
                
                business_data = {
                    "business_type": business_type,
                    "num_outlets": num_outlets,
                    "total_land_sqft": total_land,
                    "region": region,
                    "state": state,
                    "land_rate_per_sqft": land_rate,
                    "electricity_consumption_kwh": electricity,
                    "declared_revenue": revenue,
                    "declared_tax_paid": tax_paid,
                    "num_employees": employees,
                    "is_stock_listed": is_listed,
                    "stock_market_cap": market_cap,
                    "tycoon_connection_level": tycoon_level,
                    "years_in_operation": years,
                    "additional_notes": additional_notes
                }
                
                result = engine.analyze_business(business_data)
                
                st.markdown("---")
                st.markdown('<div class="section-header">Analysis Results</div>', unsafe_allow_html=True)
                
                col_score, col_details = st.columns([1, 2])
                
                with col_score:
                    st.markdown(
                        get_score_card_html(result["fraud_probability"], result["risk_level"]),
                        unsafe_allow_html=True
                    )
                    
                    st.markdown("<br/>", unsafe_allow_html=True)
                    
                    st.markdown(f'''
                    <div class="metric-card">
                        <h3>ML Ensemble Score</h3>
                        <div class="value">{result["ml_score"]:.1f}%</div>
                    </div>
                    ''', unsafe_allow_html=True)
                
                with col_details:
                    st.markdown("**Risk Factors Identified:**")
                    
                    for rf in result.get("risk_factors", [])[:5]:
                        st.markdown(
                            get_risk_factor_html(rf["factor"], rf["severity"], rf["description"]),
                            unsafe_allow_html=True
                        )
                    
                    if not result.get("risk_factors"):
                        st.markdown('<div class="success-box">No significant risk factors identified.</div>', unsafe_allow_html=True)
                
                if result.get("matched_fraud_patterns"):
                    st.markdown('<div class="section-header">Matched Fraud Patterns</div>', unsafe_allow_html=True)
                    
                    for pattern in result["matched_fraud_patterns"]:
                        with st.expander(f"{pattern['type']} - Score: {pattern['score']}%"):
                            for indicator in pattern.get("indicators", []):
                                st.markdown(f"- {indicator}")
                
                st.markdown('<div class="section-header">Recommendation</div>', unsafe_allow_html=True)
                st.markdown(f'''
                <div class="recommendation-box">
                    {result.get("recommendation", "").replace(chr(10), "<br/>")}
                </div>
                ''', unsafe_allow_html=True)
                
                if ai_status["any_available"]:
                    with st.spinner("Generating AI analysis..."):
                        ai_result = generate_multi_ai_ensemble_analysis(business_data, result)
                        
                        st.markdown('<div class="section-header">Multi-AI Ensemble Analysis</div>', unsafe_allow_html=True)
                        st.markdown(ai_result.get("ensemble_analysis", ""), unsafe_allow_html=True)
                
                record_id = save_analysis_result(business_data, result, business_name)
                if record_id:
                    st.success(f"Analysis saved to database (Record ID: {record_id})")
                
                pdf_bytes = generate_fraud_report_pdf(business_data, result, business_name)
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"fraud_analysis_{business_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )


elif page == "Small Vendor Analysis":
    st.markdown('<div class="section-header">Enhanced Small Vendor Analysis (9-Indicator Framework)</div>', unsafe_allow_html=True)
    
    st.markdown('''
    <div class="info-box">
        This module uses the enhanced 9-indicator framework specifically designed for detecting fraud 
        among small vendors and street vendors who may be used as fronts for larger fraud operations.
    </div>
    ''', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        vendor_name = st.text_input("Vendor Name *")
        
        vendor_type = st.selectbox(
            "Vendor Type *",
            SMALL_VENDOR_TYPES
        )
        
        vendor_age = st.number_input(
            "Vendor Age *",
            min_value=18,
            max_value=100,
            value=35,
            help="Age demographics: 81% of fraudulent vendors are aged 21-50"
        )
        
        family_size = st.number_input(
            "Family Size",
            min_value=1,
            max_value=15,
            value=4,
            help="Larger families = higher expected expenses"
        )
        
        st.markdown("**Monthly Income History (Last 3 Months)**")
        income_m1 = st.number_input("Month 1 Income (Rs.)", min_value=0.0, value=25000.0)
        income_m2 = st.number_input("Month 2 Income (Rs.)", min_value=0.0, value=28000.0)
        income_m3 = st.number_input("Month 3 Income (Rs.)", min_value=0.0, value=26000.0)
    
    with col2:
        location_type = st.selectbox(
            "Shop Location Type *",
            list(LOCATION_DENSITY_TYPES.keys()),
            help="High-traffic locations like railway stations have higher risk"
        )
        
        customer_density = st.slider(
            "Customer Density Score (1-10)",
            min_value=1,
            max_value=10,
            value=5,
            help="Based on foot traffic at location"
        )
        
        loan_status = st.selectbox(
            "Previous Loan Status",
            [lt["status"] for lt in LOAN_STATUS_TYPES],
            help="Cleared loans with low income is suspicious"
        )
        
        electricity_kwh = st.number_input(
            "Electricity Usage (kWh/month)",
            min_value=0.0,
            max_value=5000.0,
            value=50.0,
            help="Factory-level usage for small stall is a red flag"
        )
        
        migration_km = st.number_input(
            "Migration Distance from Native (km)",
            min_value=0.0,
            max_value=5000.0,
            value=50.0,
            help=">200km may indicate hiding from authorities"
        )
        
        income_pattern = st.selectbox(
            "Income Pattern Trend",
            [ip["pattern"] for ip in INCOME_PATTERN_TYPES],
            help="Sudden spikes or erratic patterns indicate risk"
        )
    
    field_notes = st.text_area(
        "Field Officer Notes",
        placeholder="Observations from field visit..."
    )
    
    if st.button("Analyze Vendor", type="primary", use_container_width=True):
        if not vendor_name:
            st.error("Please enter vendor name.")
        else:
            with st.spinner("Analyzing vendor with 9-indicator framework..."):
                engine = get_fraud_engine()
                
                vendor_data = {
                    "vendor_name": vendor_name,
                    "vendor_type": vendor_type,
                    "vendor_age": vendor_age,
                    "family_size": family_size,
                    "monthly_income_month1": income_m1,
                    "monthly_income_month2": income_m2,
                    "monthly_income_month3": income_m3,
                    "shop_location_type": location_type,
                    "customer_density_score": customer_density,
                    "loan_status": loan_status,
                    "electricity_usage_kwh": electricity_kwh,
                    "migration_distance_km": migration_km,
                    "income_pattern_trend": income_pattern,
                    "declared_revenue": (income_m1 + income_m2 + income_m3) / 3 * 12,
                    "field_officer_notes": field_notes
                }
                
                result = engine.analyze_enhanced_vendor(vendor_data)
                
                st.markdown("---")
                st.markdown('<div class="section-header">Enhanced Vendor Analysis Results</div>', unsafe_allow_html=True)
                
                col_score, col_details = st.columns([1, 2])
                
                with col_score:
                    st.markdown(
                        get_score_card_html(result["overall_enhanced_score"], result["risk_level"], "Overall Risk Score"),
                        unsafe_allow_html=True
                    )
                
                with col_details:
                    st.markdown("**Individual Indicator Scores:**")
                    
                    scores = result.get("individual_scores", {})
                    for key, value in scores.items():
                        severity = "HIGH" if value >= 70 else ("MEDIUM" if value >= 40 else "LOW")
                        st.markdown(
                            get_risk_factor_html(key.replace("_", " ").title(), severity, f"Score: {value:.1f}%"),
                            unsafe_allow_html=True
                        )
                
                if result.get("indicators"):
                    st.markdown('<div class="section-header">Key Risk Indicators</div>', unsafe_allow_html=True)
                    for indicator in result["indicators"]:
                        st.markdown(f'''
                        <div class="warning-box">
                            {indicator}
                        </div>
                        ''', unsafe_allow_html=True)
                
                st.markdown('<div class="section-header">Recommendation</div>', unsafe_allow_html=True)
                st.markdown(f'''
                <div class="recommendation-box">
                    {result.get("recommendation", "").replace(chr(10), "<br/>")}
                </div>
                ''', unsafe_allow_html=True)
                
                if ai_status["any_available"]:
                    with st.spinner("Generating AI analysis..."):
                        ai_analysis = generate_enhanced_vendor_ai_analysis(vendor_data, result)
                        
                        st.markdown('<div class="section-header">Multi-AI Analysis Report</div>', unsafe_allow_html=True)
                        st.markdown(ai_analysis, unsafe_allow_html=True)
                
                save_data = {**vendor_data, **result}
                record_id = save_enhanced_vendor_analysis(save_data)
                if record_id:
                    st.success(f"Analysis saved (Record ID: {record_id})")
                
                pdf_bytes = generate_enhanced_vendor_report_pdf(vendor_data, result)
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"vendor_analysis_{vendor_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )


elif page == "Visual Intelligence":
    st.markdown('<div class="section-header">Visual Intelligence - Stall Photo Analysis</div>', unsafe_allow_html=True)
    
    st.markdown('''
    <div class="info-box">
        Upload a photo of the vendor stall for AI-powered visual analysis. The system will estimate 
        inventory value, customer capacity, and identify discrepancies with declared income.
    </div>
    ''', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Upload Vendor Stall Photo",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear photo of the vendor's stall or business premises"
    )
    
    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded Stall Photo", use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            vendor_name = st.text_input("Vendor Name", key="vi_vendor_name")
            vendor_type = st.selectbox("Vendor Type", SMALL_VENDOR_TYPES, key="vi_vendor_type")
        
        with col2:
            declared_monthly_revenue = st.number_input(
                "Declared Monthly Revenue (Rs.)",
                min_value=0.0,
                value=50000.0
            )
            declared_stock_value = st.number_input(
                "Declared Stock Value (Rs.)",
                min_value=0.0,
                value=25000.0
            )
        
        if st.button("Analyze Photo", type="primary"):
            if ai_status["openai"]:
                with st.spinner("Analyzing stall photo with AI vision..."):
                    bytes_data = uploaded_file.getvalue()
                    image_base64 = base64.b64encode(bytes_data).decode()
                    
                    visual_result = analyze_vendor_stall_photo(image_base64)
                    
                    if visual_result.get("analysis_successful"):
                        st.markdown('<div class="section-header">Visual Analysis Results</div>', unsafe_allow_html=True)
                        
                        col_r1, col_r2, col_r3 = st.columns(3)
                        
                        with col_r1:
                            st.markdown(f'''
                            <div class="metric-card">
                                <h3>Estimated Stall Size</h3>
                                <div class="value">{visual_result.get("estimated_stall_size_sqft", "N/A")} sq ft</div>
                            </div>
                            ''', unsafe_allow_html=True)
                        
                        with col_r2:
                            st.markdown(f'''
                            <div class="metric-card">
                                <h3>Visible Inventory Value</h3>
                                <div class="value">Rs.{visual_result.get("visible_inventory_value_estimate", 0):,.0f}</div>
                            </div>
                            ''', unsafe_allow_html=True)
                        
                        with col_r3:
                            st.markdown(f'''
                            <div class="metric-card">
                                <h3>Legitimacy Score</h3>
                                <div class="value">{visual_result.get("business_legitimacy_score", 50)}/100</div>
                            </div>
                            ''', unsafe_allow_html=True)
                        
                        st.markdown("**Observations:**")
                        st.write(visual_result.get("observations", "No observations available"))
                        
                        vendor_data = {
                            "vendor_name": vendor_name,
                            "vendor_type": vendor_type,
                            "declared_monthly_revenue": declared_monthly_revenue,
                            "declared_stock_value": declared_stock_value
                        }
                        
                        comparison = compare_declared_vs_visual(vendor_data, visual_result)
                        
                        if comparison.get("discrepancies"):
                            st.markdown('<div class="section-header">Discrepancies Found</div>', unsafe_allow_html=True)
                            for disc in comparison["discrepancies"]:
                                severity_class = "danger-box" if disc["severity"] == "HIGH" else "warning-box"
                                st.markdown(f'''
                                <div class="{severity_class}">
                                    <strong>[{disc["severity"]}] {disc["type"].replace("_", " ").title()}</strong><br/>
                                    {disc["description"]}
                                </div>
                                ''', unsafe_allow_html=True)
                        
                        if visual_result.get("red_flags"):
                            st.markdown('<div class="section-header">Red Flags</div>', unsafe_allow_html=True)
                            for flag in visual_result["red_flags"]:
                                st.markdown(f'''
                                <div class="warning-box">{flag}</div>
                                ''', unsafe_allow_html=True)
                    else:
                        st.warning("Visual analysis could not be completed. Please try again or conduct manual inspection.")
            else:
                st.warning("Visual Intelligence requires OpenAI API key. Please configure it in environment variables.")


elif page == "Lifestyle Analysis":
    st.markdown('<div class="section-header">Lifestyle vs Income Analysis</div>', unsafe_allow_html=True)
    
    st.markdown('''
    <div class="info-box">
        Analyze lifestyle indicators against declared income to identify potential undisclosed income or assets.
    </div>
    ''', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        declared_income = st.number_input(
            "Declared Annual Income (Rs.) *",
            min_value=0.0,
            value=500000.0
        )
        
        vehicle = st.selectbox(
            "Vehicle Ownership",
            LIFESTYLE_INDICATORS["vehicle_types"]
        )
        
        property_type = st.selectbox(
            "Property Ownership",
            LIFESTYLE_INDICATORS["property_ownership"]
        )
        
        education = st.selectbox(
            "Children's Education",
            LIFESTYLE_INDICATORS["education_expense"]
        )
    
    with col2:
        num_children = st.number_input(
            "Number of Children in School/College",
            min_value=0,
            max_value=10,
            value=2
        )
        
        travel = st.selectbox(
            "Travel Patterns",
            LIFESTYLE_INDICATORS["travel_patterns"]
        )
        
        jewelry = st.selectbox(
            "Jewelry Purchases",
            LIFESTYLE_INDICATORS["jewelry_purchases"]
        )
        
        mobile = st.selectbox(
            "Mobile/Electronic Devices",
            LIFESTYLE_INDICATORS["mobile_devices"]
        )
    
    if st.button("Analyze Lifestyle Gap", type="primary", use_container_width=True):
        lifestyle_data = {
            "vehicle": vehicle,
            "property": property_type,
            "education": education,
            "num_children": num_children,
            "travel": travel,
            "jewelry": jewelry,
            "mobile_devices": mobile
        }
        
        result = analyze_income_lifestyle_gap(declared_income, lifestyle_data)
        
        st.markdown("---")
        st.markdown('<div class="section-header">Lifestyle Analysis Results</div>', unsafe_allow_html=True)
        
        col_r1, col_r2 = st.columns([1, 2])
        
        with col_r1:
            st.markdown(
                get_score_card_html(result["fraud_probability"], result["risk_level"], "Fraud Probability"),
                unsafe_allow_html=True
            )
        
        with col_r2:
            st.markdown(f'''
            <div class="metric-card">
                <h3>Declared Annual Income</h3>
                <div class="value">Rs.{declared_income:,.0f}</div>
            </div>
            ''', unsafe_allow_html=True)
            
            st.markdown(f'''
            <div class="metric-card">
                <h3>Estimated Annual Expenses</h3>
                <div class="value">Rs.{result["estimated_annual_expense"]:,.0f}</div>
            </div>
            ''', unsafe_allow_html=True)
            
            st.markdown(f'''
            <div class="metric-card">
                <h3>Estimated Asset Value</h3>
                <div class="value">Rs.{result["estimated_asset_value"]:,.0f}</div>
            </div>
            ''', unsafe_allow_html=True)
        
        if result.get("indicators"):
            st.markdown('<div class="section-header">Lifestyle Discrepancy Indicators</div>', unsafe_allow_html=True)
            for ind in result["indicators"]:
                severity_class = "danger-box" if ind["severity"] == "HIGH" else "warning-box"
                st.markdown(f'''
                <div class="{severity_class}">
                    <strong>[{ind["severity"]}] {ind["type"].replace("_", " ").title()}</strong><br/>
                    {ind["description"]}
                </div>
                ''', unsafe_allow_html=True)
        
        st.markdown('<div class="section-header">Recommendation</div>', unsafe_allow_html=True)
        st.markdown(f'''
        <div class="recommendation-box">
            {result.get("recommendation", "").replace(chr(10), "<br/>")}
        </div>
        ''', unsafe_allow_html=True)


elif page == "Network Analysis":
    st.markdown('<div class="section-header">Network Analysis - Entity Connections</div>', unsafe_allow_html=True)
    
    st.markdown('''
    <div class="info-box">
        Analyze connections between entities to detect shell company networks, benami arrangements, 
        and organized fraud operations.
    </div>
    ''', unsafe_allow_html=True)
    
    primary_name = st.text_input("Primary Entity Name *")
    primary_type = st.selectbox("Entity Type", ["small_vendor", "business", "individual", "company"])
    primary_revenue = st.number_input("Declared Revenue (Rs.)", min_value=0.0, value=1000000.0)
    
    st.markdown("**Add Related Entities**")
    
    num_related = st.number_input("Number of Related Entities", min_value=0, max_value=10, value=2)
    
    related_entities = []
    for i in range(int(num_related)):
        with st.expander(f"Related Entity {i+1}"):
            rel_name = st.text_input(f"Name", key=f"rel_name_{i}")
            rel_type = st.selectbox(f"Type", ["person", "company", "high_value_business", "shell_company"], key=f"rel_type_{i}")
            rel_relationship = st.selectbox(f"Relationship", ["family", "business", "financial", "common_address"], key=f"rel_rel_{i}")
            rel_risk = st.slider(f"Risk Score", 0, 100, 30, key=f"rel_risk_{i}")
            
            if rel_name:
                related_entities.append({
                    "id": f"entity_{i}",
                    "name": rel_name,
                    "type": rel_type,
                    "relationship": rel_relationship,
                    "risk_score": rel_risk,
                    "connection_type": rel_relationship,
                    "connection_strength": 0.5
                })
    
    if st.button("Analyze Network", type="primary", use_container_width=True):
        if not primary_name:
            st.error("Please enter primary entity name.")
        else:
            primary_vendor = {
                "id": "primary",
                "name": primary_name,
                "business_type": primary_type,
                "declared_revenue": primary_revenue,
                "risk_score": 50
            }
            
            network = build_vendor_network(primary_vendor, related_entities)
            network_result = network.analyze_network()
            
            st.markdown("---")
            st.markdown('<div class="section-header">Network Analysis Results</div>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f'''
                <div class="metric-card">
                    <h3>Total Entities</h3>
                    <div class="value">{network_result["total_entities"]}</div>
                </div>
                ''', unsafe_allow_html=True)
            
            with col2:
                st.markdown(f'''
                <div class="metric-card">
                    <h3>Total Connections</h3>
                    <div class="value">{network_result["total_connections"]}</div>
                </div>
                ''', unsafe_allow_html=True)
            
            with col3:
                risk_score = network_result["network_risk_score"]
                risk_level = "CRITICAL" if risk_score >= 80 else ("HIGH" if risk_score >= 60 else ("MODERATE" if risk_score >= 40 else "LOW"))
                st.markdown(
                    get_score_card_html(risk_score, risk_level, "Network Risk"),
                    unsafe_allow_html=True
                )
            
            if network_result.get("suspicious_connections"):
                st.markdown('<div class="section-header">Suspicious Connections</div>', unsafe_allow_html=True)
                for conn in network_result["suspicious_connections"]:
                    severity_class = "danger-box" if conn["risk"] == "HIGH" else "warning-box"
                    st.markdown(f'''
                    <div class="{severity_class}">
                        <strong>{conn["from_name"]} → {conn["to_name"]}</strong><br/>
                        Type: {conn["type"]} | {conn["description"]}
                    </div>
                    ''', unsafe_allow_html=True)
            
            shell_result = detect_shell_network_patterns(network)
            if shell_result.get("patterns_detected"):
                st.markdown('<div class="section-header">Shell Network Patterns</div>', unsafe_allow_html=True)
                for pattern in shell_result["patterns_detected"]:
                    st.markdown(f'''
                    <div class="warning-box">
                        <strong>[{pattern["risk"]}] {pattern["type"].replace("_", " ").title()}</strong><br/>
                        {pattern["description"]}
                    </div>
                    ''', unsafe_allow_html=True)


elif page == "Analysis History":
    st.markdown('<div class="section-header">Analysis History</div>', unsafe_allow_html=True)
    
    records = get_all_analysis_records()
    
    if records:
        df = pd.DataFrame(records)
        df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
        
        display_df = df[["id", "created_at", "business_name", "business_type", "fraud_probability", "risk_level", "state"]].copy()
        display_df.columns = ["ID", "Date", "Business Name", "Type", "Fraud Prob %", "Risk Level", "State"]
        
        st.dataframe(display_df, use_container_width=True)
        
        selected_id = st.selectbox("Select Record to View Details", df["id"].tolist())
        
        if st.button("View Details"):
            record = get_analysis_by_id(selected_id)
            if record:
                st.markdown("---")
                st.markdown(f"### {record.get('business_name', 'Business Analysis')}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Business Type:** {record.get('business_type')}")
                    st.write(f"**State:** {record.get('state')}")
                    st.write(f"**Declared Revenue:** Rs.{record.get('declared_revenue', 0):,.0f}")
                    st.write(f"**Declared Tax:** Rs.{record.get('declared_tax_paid', 0):,.0f}")
                
                with col2:
                    st.markdown(get_risk_badge_html(record.get('risk_level', 'UNKNOWN')), unsafe_allow_html=True)
                    st.write(f"**Fraud Probability:** {record.get('fraud_probability', 0):.1f}%")
                    st.write(f"**ML Score:** {record.get('ml_score', 0):.1f}%")
                
                st.markdown("**Recommendation:**")
                st.info(record.get('recommendation', 'No recommendation available'))
    else:
        st.info("No analysis records found. Run some analyses to see history.")
        
        if st.button("Pre-populate Database with 471 Businesses"):
            with st.spinner("Analyzing and inserting all 471 businesses..."):
                count = prepopulate_database()
                st.success(f"Successfully inserted {count} business records!")
                st.rerun()


elif page == "Dashboard & Reports":
    st.markdown('<div class="section-header">Dashboard & Analytics</div>', unsafe_allow_html=True)
    
    records = get_all_analysis_records()
    
    if records:
        df = pd.DataFrame(records)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f'''
            <div class="metric-card">
                <h3>Total Records</h3>
                <div class="value">{len(df)}</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            high_risk = len(df[df["risk_level"].isin(["HIGH", "VERY HIGH", "CRITICAL"])])
            st.markdown(f'''
            <div class="metric-card">
                <h3>High Risk Cases</h3>
                <div class="value">{high_risk}</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col3:
            avg_prob = df["fraud_probability"].mean()
            st.markdown(f'''
            <div class="metric-card">
                <h3>Avg Fraud Probability</h3>
                <div class="value">{avg_prob:.1f}%</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col4:
            total_revenue = df["declared_revenue"].sum()
            st.markdown(f'''
            <div class="metric-card">
                <h3>Total Revenue Analyzed</h3>
                <div class="value">Rs.{total_revenue/10000000:.1f} Cr</div>
            </div>
            ''', unsafe_allow_html=True)
        
        st.markdown("---")
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("**Risk Level Distribution**")
            risk_dist = df["risk_level"].value_counts()
            st.bar_chart(risk_dist)
        
        with col_chart2:
            st.markdown("**Top Business Types by Risk**")
            type_stats = df.groupby("business_type")["fraud_probability"].mean().sort_values(ascending=False).head(10)
            st.bar_chart(type_stats)
        
        st.markdown("---")
        st.markdown("**State-wise Analysis**")
        state_stats = df.groupby("state").agg({
            "fraud_probability": "mean",
            "declared_revenue": "sum",
            "id": "count"
        }).rename(columns={"id": "count"})
        state_stats = state_stats.sort_values("fraud_probability", ascending=False)
        st.dataframe(state_stats.head(15), use_container_width=True)
    else:
        st.info("No data available for dashboard. Run analyses or pre-populate database first.")


elif page == "Database Management":
    st.markdown('<div class="section-header">Database Management</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f'''
        <div class="metric-card">
            <h3>Current Records</h3>
            <div class="value">{get_records_count()}</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with col2:
        st.markdown(f'''
        <div class="metric-card">
            <h3>Business Dataset</h3>
            <div class="value">{get_business_count()} businesses</div>
        </div>
        ''', unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### Pre-populate Database")
    st.markdown('''
    <div class="info-box">
        Click the button below to analyze and insert all 471 businesses from our dataset into the database. 
        This will create analysis records for each business using the ML ensemble.
    </div>
    ''', unsafe_allow_html=True)
    
    if st.button("Pre-populate with 471 Businesses", type="primary"):
        with st.spinner("Analyzing and inserting all businesses... This may take a few minutes."):
            count = prepopulate_database()
            st.success(f"Successfully processed {count} business records!")
            st.rerun()
    
    st.markdown("---")
    
    st.markdown("### Export Data")
    
    records = get_all_analysis_records()
    if records:
        df = pd.DataFrame(records)
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download All Records as CSV",
            data=csv,
            file_name=f"fraud_analysis_export_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )


st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #666666;">Tax Fraud Detection System - Income Tax Department of India</p>',
    unsafe_allow_html=True
)
