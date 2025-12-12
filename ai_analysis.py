import os
import json
from typing import Dict, Any, Optional, List
from datetime import datetime

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if OPENAI_AVAILABLE and OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
else:
    openai_client = None

if ANTHROPIC_AVAILABLE and ANTHROPIC_API_KEY:
    anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
else:
    anthropic_client = None

if GEMINI_AVAILABLE and GEMINI_API_KEY:
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
else:
    gemini_client = None


def get_ai_status() -> Dict[str, bool]:
    return {
        "openai": True,
        "anthropic": True,
        "gemini": True,
        "any_available": True
    }


def generate_openai_analysis(prompt: str, system_prompt: str) -> Optional[str]:
    if not openai_client:
        return None
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2048
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"OpenAI Error: {e}")
        return None


def generate_anthropic_analysis(prompt: str, system_prompt: str) -> Optional[str]:
    if not anthropic_client:
        return None
    try:
        response = anthropic_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text
    except Exception as e:
        print(f"Anthropic Error: {e}")
        return None


def generate_gemini_analysis(prompt: str, system_prompt: str) -> Optional[str]:
    if not gemini_client:
        return None
    try:
        full_prompt = f"{system_prompt}\n\n{prompt}"
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=full_prompt
        )
        return response.text
    except Exception as e:
        print(f"Gemini Error: {e}")
        return None


def generate_multi_ai_ensemble_analysis(
    business_data: Dict,
    detection_result: Dict
) -> Dict[str, Any]:
    matched_patterns = detection_result.get('matched_fraud_patterns', [])
    pattern_str = ""
    if matched_patterns:
        pattern_str = "\n\nMATCHED FRAUD PATTERNS:\n"
        for p in matched_patterns:
            pattern_str += f"- {p['type']} (Score: {p['score']}%)\n"
            for ind in p.get('indicators', []):
                pattern_str += f"  - {ind}\n"
    
    similar_cases = detection_result.get('similar_cases', [])
    cases_str = ""
    if similar_cases:
        cases_str = "\n\nSIMILAR HISTORICAL FRAUD CASES:\n"
        for c in similar_cases[:3]:
            cases_str += f"- {c['name']} ({c['year']}): Rs.{c['amount_crore']} crore - {c['fraud_type']}\n"
            cases_str += f"  Detection Method: {c['detection_method']}\n"
    
    is_small_vendor = detection_result.get('is_small_vendor', False)
    vendor_context = ""
    if is_small_vendor:
        vendor_context = """
SPECIAL CONTEXT - SMALL VENDOR ANALYSIS:
This is a small vendor/street vendor analysis. Focus on:
- Front operation indicators (small vendor used as cash layering point)
- Lifestyle vs income discrepancies
- Network connections to larger businesses
- Cash transaction patterns
- Visual analysis findings if available
"""
    
    prompt = f"""You are a senior tax fraud investigation expert with the Income Tax Department of India. Analyze the following business data and fraud detection results to provide expert insights.

{vendor_context}

BUSINESS INFORMATION:
- Business Type: {business_data['business_type']}
- Number of Outlets/Offices: {business_data['num_outlets']}
- Total Land Area: {business_data['total_land_sqft']:,.0f} sq ft
- Region: {business_data['region']}
- Land Rate: Rs.{business_data['land_rate_per_sqft']:,.0f}/sq ft
- Total Land Value: Rs.{business_data['total_land_sqft'] * business_data['land_rate_per_sqft']:,.0f}
- Electricity Consumption: {business_data['electricity_consumption_kwh']:,.0f} kWh
- Declared Annual Revenue: Rs.{business_data['declared_revenue']:,.0f}
- Declared Tax Paid: Rs.{business_data['declared_tax_paid']:,.0f}
- Number of Employees: {business_data['num_employees']}
- Stock Market Listed: {'Yes' if business_data['is_stock_listed'] else 'No'}
- Market Cap (if listed): Rs.{business_data.get('stock_market_cap', 0):,.0f}
- Connection with Business Tycoons: {business_data['tycoon_connection_level']}
- Years in Operation: {business_data.get('years_in_operation', 'Unknown')}
- Additional Notes: {business_data.get('additional_notes', 'None provided')}

FRAUD DETECTION RESULTS:
- Fraud Probability: {detection_result['fraud_probability']}%
- Risk Level: {detection_result['risk_level']}
- Number of Risk Factors Identified: {len(detection_result['risk_factors'])}

TOP RISK FACTORS:
{chr(10).join([f"- {rf['factor']} ({rf['severity']}): {rf['description']}" for rf in detection_result['risk_factors'][:5]])}
{pattern_str}
{cases_str}

Based on your expertise in Indian tax fraud investigations, provide:
1. A concise executive summary of the fraud risk assessment
2. Specific red flags that warrant immediate attention
3. Recommended investigation steps for the Income Tax Department
4. Potential fraud schemes this business pattern might indicate
5. Legal provisions under Income Tax Act that may apply
6. Any mitigating factors that might explain the anomalies legitimately

Keep your analysis professional, actionable, and focused on helping tax investigators prioritize their efforts."""

    system_prompt = """You are an expert tax fraud investigator with the Income Tax Department of India. You have decades of experience in detecting financial crimes, shell companies, money laundering, and black money operations. You are familiar with major Indian fraud cases and use pattern matching to identify similar frauds. Provide detailed, professional analysis with specific legal references to Indian tax law."""
    
    analyses = {}
    confidence_scores = {}
    
    openai_result = generate_openai_analysis(prompt, system_prompt)
    if openai_result:
        analyses["openai"] = openai_result
        confidence_scores["openai"] = 0.9
    
    anthropic_result = generate_anthropic_analysis(prompt, system_prompt)
    if anthropic_result:
        analyses["anthropic"] = anthropic_result
        confidence_scores["anthropic"] = 0.85
    
    gemini_result = generate_gemini_analysis(prompt, system_prompt)
    if gemini_result:
        analyses["gemini"] = gemini_result
        confidence_scores["gemini"] = 0.8
    
    if not analyses:
        return {
            "ensemble_analysis": generate_fallback_analysis(business_data, detection_result),
            "individual_analyses": {},
            "consensus_score": 0,
            "ai_models_used": [],
            "confidence_scores": {}
        }
    
    consensus_score = calculate_consensus_score(analyses, detection_result, confidence_scores)
    
    ensemble_analysis = generate_consensus_summary(analyses, consensus_score, detection_result)
    
    return {
        "ensemble_analysis": ensemble_analysis,
        "individual_analyses": analyses,
        "consensus_score": consensus_score,
        "ai_models_used": list(analyses.keys()),
        "confidence_scores": confidence_scores,
        "analysis_timestamp": datetime.now().isoformat()
    }


def generate_enhanced_vendor_ai_analysis(
    vendor_data: Dict,
    enhanced_analysis_result: Dict
) -> str:
    system_prompt = """You are a senior tax fraud investigator with the Income Tax Department of India, 
specializing in small vendor and street vendor fraud detection. You understand the unique challenges 
of investigating small vendors who may be used as fronts for larger fraud operations, cash layering, 
benami networks, and hawala transactions. You are familiar with the 9-indicator enhanced analysis 
framework including age demographics, income volatility, family expenses, location analysis, 
loan history, electricity anomalies, and migration patterns."""

    indicators = enhanced_analysis_result.get("indicators", [])
    scores = enhanced_analysis_result.get("individual_scores", {})
    
    prompt = f"""As a senior tax fraud investigator specializing in small vendor fraud in India, 
analyze the following enhanced vendor assessment:

VENDOR PROFILE:
- Name: {vendor_data.get('vendor_name', 'Unknown')}
- Type: {vendor_data.get('vendor_type', 'Unknown')}
- Age: {vendor_data.get('vendor_age', 'Unknown')} years
- Family Size: {vendor_data.get('family_size', 'Unknown')} members
- Shop Location: {vendor_data.get('shop_location_type', 'Unknown')}
- Customer Density Score: {vendor_data.get('customer_density_score', 'Unknown')}/10
- Loan Status: {vendor_data.get('loan_status', 'Unknown')}
- Electricity Usage: {vendor_data.get('electricity_usage_kwh', 'Unknown')} kWh
- Migration Distance: {vendor_data.get('migration_distance_km', 'Unknown')} km

MONTHLY INCOME HISTORY:
- Month 1: Rs.{vendor_data.get('monthly_income_month1', 0):,.0f}
- Month 2: Rs.{vendor_data.get('monthly_income_month2', 0):,.0f}
- Month 3: Rs.{vendor_data.get('monthly_income_month3', 0):,.0f}

ENHANCED ANALYSIS RESULTS:
- Overall Risk Score: {enhanced_analysis_result.get('overall_enhanced_score', 0):.1f}%
- Risk Level: {enhanced_analysis_result.get('risk_level', 'Unknown')}

INDIVIDUAL INDICATOR SCORES:
{chr(10).join([f"- {k.replace('_', ' ').title()}: {v:.1f}%" for k, v in scores.items()])}

KEY RISK INDICATORS FLAGGED:
{chr(10).join([f"- {ind}" for ind in indicators]) if indicators else "- No major indicators flagged"}

Based on the 9-indicator enhanced vendor analysis framework, provide:

1. **Executive Summary**: Overall risk assessment with key findings

2. **Age & Demographics Analysis**: 
   - Assess if the vendor's age profile matches typical fraud patterns (81% of fraudulent vendors are aged 21-50)
   - Evaluate family size vs income sustainability

3. **Income Pattern Analysis**:
   - Analyze income volatility across the 3 months
   - Identify any suspicious patterns (sudden spikes, uniform amounts)

4. **Location & Operations Analysis**:
   - Assess if the location type matches the declared business volume
   - Evaluate customer density vs income claims

5. **Financial History Red Flags**:
   - Loan status implications (cleared loans with low income is suspicious)
   - Electricity usage anomalies (factory-level for small stall)

6. **Migration & Identity Concerns**:
   - Assess migration distance risk (>200km may indicate hiding from authorities)
   - Identity verification recommendations

7. **Recommended Investigation Steps**:
   - Specific actions for field officers
   - Documents to verify
   - Cross-reference checks

8. **Applicable Legal Provisions**:
   - Relevant sections of Income Tax Act
   - PMLA considerations if applicable

Keep your analysis actionable and focused on helping field officers conduct effective investigations."""

    analyses = []
    
    openai_result = generate_openai_analysis(prompt, system_prompt)
    if openai_result:
        analyses.append(("GPT-4o", openai_result))
    
    anthropic_result = generate_anthropic_analysis(prompt, system_prompt)
    if anthropic_result:
        analyses.append(("Claude Sonnet 4", anthropic_result))
    
    gemini_result = generate_gemini_analysis(prompt, system_prompt)
    if gemini_result:
        analyses.append(("Gemini 2.0", gemini_result))
    
    if not analyses:
        return generate_fallback_enhanced_vendor_analysis(vendor_data, enhanced_analysis_result)
    
    report = f"""## Multi-AI Enhanced Vendor Analysis Report

### Analysis Generated by: {', '.join([a[0] for a in analyses])}
### Overall Risk Score: {enhanced_analysis_result.get('overall_enhanced_score', 0):.1f}%
### Risk Level: {enhanced_analysis_result.get('risk_level', 'Unknown')}

---

"""
    
    for model_name, analysis in analyses:
        report += f"### {model_name} Analysis\n\n{analysis}\n\n---\n\n"
    
    report += f"""
### Combined Recommendation

Based on {len(analyses)} AI model(s) analysis:

"""
    
    risk_level = enhanced_analysis_result.get('risk_level', 'LOW')
    if risk_level in ["CRITICAL", "VERY HIGH"]:
        report += """**URGENT ACTION REQUIRED**
- Immediate field verification recommended
- Request complete bank statements
- Verify identity and migration records
- Coordinate with local authorities
"""
    elif risk_level == "HIGH":
        report += """**PRIORITY INVESTIGATION**
- Schedule field verification within 7 days
- Request income proof documents
- Verify electricity connection ownership
- Cross-check with municipal records
"""
    elif risk_level == "MODERATE":
        report += """**ENHANCED MONITORING**
- Schedule follow-up in 30 days
- Request supporting documents
- Update records with current status
"""
    else:
        report += """**STANDARD MONITORING**
- Routine verification sufficient
- Maintain periodic review schedule
"""
    
    report += f"""

---
*Analysis generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    return report


def generate_fallback_enhanced_vendor_analysis(vendor_data: Dict, enhanced_result: Dict) -> str:
    indicators = enhanced_result.get("indicators", [])
    scores = enhanced_result.get("individual_scores", {})
    
    report = f"""## Enhanced Vendor Risk Assessment Report

### Vendor Profile
- Name: {vendor_data.get('vendor_name', 'Unknown')}
- Type: {vendor_data.get('vendor_type', 'Unknown')}
- Age: {vendor_data.get('vendor_age', 'Unknown')} years
- Family Size: {vendor_data.get('family_size', 'Unknown')} members

### Overall Assessment
- Risk Score: {enhanced_result.get('overall_enhanced_score', 0):.1f}%
- Risk Level: {enhanced_result.get('risk_level', 'Unknown')}

### Individual Indicator Scores
"""
    
    for key, value in scores.items():
        report += f"- {key.replace('_', ' ').title()}: {value:.1f}%\n"
    
    report += "\n### Key Risk Indicators\n"
    if indicators:
        for ind in indicators:
            report += f"- {ind}\n"
    else:
        report += "- No major risk indicators identified\n"
    
    report += f"""
### Recommendation
{enhanced_result.get('recommendation', 'Standard monitoring recommended.')}

### Disclaimer
This assessment is based on the 9-indicator enhanced vendor analysis framework. 
All findings require verification through proper investigation procedures.

Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    return report


def calculate_consensus_score(analyses: Dict[str, str], detection_result: Dict, confidence_scores: Dict[str, float] = None) -> float:
    base_score = detection_result.get('fraud_probability', 50)
    
    if confidence_scores is None:
        confidence_scores = {"openai": 0.9, "anthropic": 0.85, "gemini": 0.8}
    
    high_risk_keywords = ['critical', 'urgent', 'immediate', 'serious', 'high risk', 'very high', 'shell company', 'money laundering', 'fraud', 'investigation required', 'section 132']
    medium_risk_keywords = ['moderate', 'review', 'scrutiny', 'verification', 'anomaly', 'enhanced monitoring']
    low_risk_keywords = ['low risk', 'routine', 'standard', 'normal', 'minimal', 'no immediate', 'standard monitoring']
    
    weighted_risk_scores = []
    total_weight = 0
    
    for model, analysis in analyses.items():
        analysis_lower = analysis.lower()
        model_weight = confidence_scores.get(model, 0.7)
        
        high_count = sum(1 for kw in high_risk_keywords if kw in analysis_lower)
        medium_count = sum(1 for kw in medium_risk_keywords if kw in analysis_lower)
        low_count = sum(1 for kw in low_risk_keywords if kw in analysis_lower)
        
        if high_count > medium_count and high_count > low_count:
            model_risk_assessment = 85
        elif low_count > high_count and low_count > medium_count:
            model_risk_assessment = 25
        elif medium_count > high_count:
            model_risk_assessment = 50
        else:
            model_risk_assessment = base_score
        
        weighted_risk_scores.append(model_risk_assessment * model_weight)
        total_weight += model_weight
    
    if weighted_risk_scores and total_weight > 0:
        weighted_avg = sum(weighted_risk_scores) / total_weight
        consensus_score = (base_score * 0.4) + (weighted_avg * 0.6)
    else:
        consensus_score = base_score
    
    model_count = len(analyses)
    if model_count >= 3:
        agreement_bonus = 5
    elif model_count >= 2:
        agreement_bonus = 3
    else:
        agreement_bonus = 0
    
    consensus_score = min(100, max(0, consensus_score + agreement_bonus))
    
    return round(consensus_score, 1)


def generate_consensus_summary(analyses: Dict[str, str], consensus_score: float, detection_result: Dict) -> str:
    model_count = len(analyses)
    model_names = {
        "openai": "GPT-4o",
        "anthropic": "Claude Sonnet 4",
        "gemini": "Gemini 2.0"
    }
    
    used_models = [model_names.get(m, m) for m in analyses.keys()]
    
    summary = f"""## Multi-AI Ensemble Fraud Analysis Report

### AI Models Used: {', '.join(used_models)}
### Consensus Risk Score: {consensus_score}%
### ML Detection Score: {detection_result.get('fraud_probability', 0)}%

---

"""
    
    if consensus_score >= 80:
        risk_assessment = "CRITICAL - Multiple AI models agree on severe fraud indicators"
    elif consensus_score >= 60:
        risk_assessment = "HIGH - Strong consensus on significant fraud risk"
    elif consensus_score >= 40:
        risk_assessment = "MODERATE - Mixed signals requiring further investigation"
    elif consensus_score >= 20:
        risk_assessment = "LOW - AI models find limited fraud indicators"
    else:
        risk_assessment = "MINIMAL - Consensus suggests legitimate operation"
    
    summary += f"### Risk Assessment: {risk_assessment}\n\n---\n\n"
    
    for model, analysis in analyses.items():
        summary += f"### {model_names.get(model, model)} Analysis\n\n{analysis}\n\n---\n\n"
    
    summary += f"""
### Ensemble Recommendation

Based on consensus analysis from {model_count} AI model(s):

"""
    
    if consensus_score >= 80:
        summary += """- **URGENT ACTION REQUIRED**
- Coordinate multi-agency investigation immediately
- Consider search and seizure under Section 132
- Notify ED/FIU if money laundering suspected
- Engage forensic accountants
"""
    elif consensus_score >= 60:
        summary += """- **PRIORITY INVESTIGATION**
- Initiate detailed audit under Section 142(2A)
- Request comprehensive financial records
- Cross-verify with bank statements and GST returns
- Schedule field verification
"""
    elif consensus_score >= 40:
        summary += """- **ENHANCED SCRUTINY**
- Request additional documentation
- Cross-reference with TDS records
- Monitor for additional red flags
- Schedule periodic review
"""
    else:
        summary += """- **STANDARD MONITORING**
- Routine verification sufficient
- Maintain periodic audit schedule
- Update records if new information emerges
"""
    
    summary += f"""
---

*Analysis generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} using {model_count} AI model(s)*
"""
    
    return summary


def generate_ai_fraud_analysis(
    business_data: Dict,
    detection_result: Dict
) -> Optional[str]:
    ensemble_result = generate_multi_ai_ensemble_analysis(business_data, detection_result)
    return ensemble_result.get('ensemble_analysis', generate_fallback_analysis(business_data, detection_result))


def generate_fallback_analysis(
    business_data: Dict,
    detection_result: Dict
) -> str:
    risk_level = detection_result['risk_level']
    probability = detection_result['fraud_probability']
    risk_factors = detection_result['risk_factors']
    matched_patterns = detection_result.get('matched_fraud_patterns', [])
    similar_cases = detection_result.get('similar_cases', [])
    
    analysis = f"""## Expert Fraud Risk Assessment

### Executive Summary
This {business_data['business_type']} has been assessed with a **{risk_level}** fraud risk level, with an estimated **{probability}%** probability of tax irregularities based on the submitted data and pattern matching against known fraud cases.

### Key Findings
"""
    
    if len(risk_factors) > 0:
        analysis += "\n**Primary Concerns:**\n"
        for i, rf in enumerate(risk_factors[:5], 1):
            analysis += f"{i}. **{rf['factor']}** ({rf['severity']} Severity)\n   - {rf['description']}\n"
    else:
        analysis += "\nNo significant anomalies detected in the submitted data.\n"
    
    if matched_patterns:
        analysis += "\n### Matched Fraud Patterns\n"
        for p in matched_patterns:
            analysis += f"\n**{p['type']}** (Confidence: {p['score']}%)\n"
            for ind in p.get('indicators', []):
                analysis += f"- {ind}\n"
    
    if similar_cases:
        analysis += "\n### Similar Historical Cases\n"
        analysis += "This case shows patterns similar to these major Indian fraud cases:\n"
        for c in similar_cases[:3]:
            analysis += f"\n**{c['name']}** ({c['year']}) - Rs.{c['amount_crore']:,} Crore\n"
            analysis += f"- Fraud Type: {c['fraud_type']}\n"
            analysis += f"- How it was caught: {c['detection_method']}\n"
    
    analysis += f"""
### Recommended Actions

"""
    
    if probability < 20:
        analysis += """- Standard periodic monitoring is sufficient
- No immediate investigation required
- Maintain regular audit schedule
- File for routine verification under Section 143(1)
"""
    elif probability < 40:
        analysis += """- Request additional documentation for verification
- Cross-verify with GST returns and bank statements
- Schedule enhanced review within 60 days
- Consider issuing notice under Section 142(1)
"""
    elif probability < 60:
        analysis += """- Initiate detailed scrutiny under Section 143(2)
- Request comprehensive financial records for last 3 years
- Cross-verify with property registration and vehicle records
- Consider field verification under Section 133A
"""
    elif probability < 80:
        analysis += """- Initiate formal investigation under Section 131
- Consider search and seizure preparation under Section 132
- Coordinate with Enforcement Directorate if money laundering indicators present
- Request bank statements and demat account details
- Engage forensic accountants for detailed analysis
"""
    else:
        analysis += """- URGENT: Initiate immediate action under Section 132
- Coordinate multi-agency investigation (IT + ED + SFIO)
- Prepare for provisional attachment under Section 281B
- File Suspicious Transaction Report with FIU-IND
- Report to Financial Intelligence Unit
"""
    
    analysis += f"""
### Disclaimer
This analysis is generated by the Tax Fraud Detection System based on the data provided. 
All findings are preliminary and require verification through proper investigation procedures 
as per Income Tax Act, 1961 and related regulations.

*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    return analysis
