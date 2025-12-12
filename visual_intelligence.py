import os
import json
import base64
from typing import Dict, Any, Optional, List
from datetime import datetime

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

if OPENAI_AVAILABLE and OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
else:
    openai_client = None


def analyze_vendor_stall_photo(image_base64: str) -> Dict:
    if not openai_client:
        return generate_fallback_visual_analysis()
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": """You are an expert tax fraud investigator analyzing vendor stall photos for the Income Tax Department of India. 
                    Your job is to assess the business scale, inventory value, customer capacity, and identify any discrepancies 
                    that might indicate fraud such as:
                    - Stall size vs declared revenue mismatch
                    - Inventory quality/quantity vs income claims
                    - Signs of hidden storage or operations
                    - Evidence of high-value transactions inconsistent with visible setup
                    
                    Provide detailed, professional analysis in JSON format."""
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": """Analyze this vendor stall photo and provide assessment in JSON format with these fields:
                            {
                                "estimated_stall_size_sqft": number,
                                "visible_inventory_value_estimate": number,
                                "estimated_daily_capacity_customers": number,
                                "estimated_daily_revenue_range": {"min": number, "max": number},
                                "equipment_quality": "basic/standard/premium",
                                "hygiene_rating": "poor/average/good/excellent",
                                "business_legitimacy_score": number (0-100),
                                "red_flags": [list of concerns],
                                "observations": "detailed text description",
                                "recommendation": "text"
                            }"""
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000
        )
        
        content = response.choices[0].message.content
        
        try:
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            result = json.loads(content)
            result["analysis_successful"] = True
            result["analysis_timestamp"] = datetime.now().isoformat()
            return result
        except json.JSONDecodeError:
            return {
                "analysis_successful": True,
                "raw_analysis": content,
                "observations": content,
                "business_legitimacy_score": 50,
                "red_flags": [],
                "analysis_timestamp": datetime.now().isoformat()
            }
            
    except Exception as e:
        print(f"Visual analysis error: {e}")
        return generate_fallback_visual_analysis()


def generate_fallback_visual_analysis() -> Dict:
    return {
        "analysis_successful": False,
        "estimated_stall_size_sqft": None,
        "visible_inventory_value_estimate": None,
        "estimated_daily_capacity_customers": None,
        "estimated_daily_revenue_range": None,
        "equipment_quality": "unknown",
        "hygiene_rating": "unknown",
        "business_legitimacy_score": 50,
        "red_flags": ["Visual analysis unavailable - manual inspection required"],
        "observations": "AI visual analysis is not available. Please conduct manual visual inspection of the vendor stall.",
        "recommendation": "Schedule field visit for physical verification",
        "analysis_timestamp": datetime.now().isoformat()
    }


def compare_declared_vs_visual(
    declared_data: Dict,
    visual_analysis: Dict
) -> Dict:
    discrepancies = []
    risk_score = 0
    
    if visual_analysis.get("estimated_daily_revenue_range"):
        visual_daily_max = visual_analysis["estimated_daily_revenue_range"].get("max", 0)
        visual_monthly_estimate = visual_daily_max * 25
        declared_monthly = declared_data.get("declared_monthly_revenue", 0)
        
        if declared_monthly > 0 and visual_monthly_estimate > 0:
            ratio = declared_monthly / visual_monthly_estimate
            
            if ratio > 3:
                discrepancies.append({
                    "type": "revenue_inflation",
                    "severity": "HIGH",
                    "description": f"Declared revenue (Rs.{declared_monthly:,.0f}) is {ratio:.1f}x higher than visual estimate (Rs.{visual_monthly_estimate:,.0f})"
                })
                risk_score += 35
            elif ratio < 0.3:
                discrepancies.append({
                    "type": "revenue_underreporting",
                    "severity": "MEDIUM",
                    "description": f"Declared revenue seems low compared to visible business capacity"
                })
                risk_score += 20
    
    if visual_analysis.get("visible_inventory_value_estimate"):
        visual_inventory = visual_analysis["visible_inventory_value_estimate"]
        declared_stock = declared_data.get("declared_stock_value", 0)
        
        if declared_stock > 0 and visual_inventory > 0:
            if declared_stock > visual_inventory * 5:
                discrepancies.append({
                    "type": "inventory_inflation",
                    "severity": "HIGH",
                    "description": f"Declared stock value significantly exceeds visible inventory"
                })
                risk_score += 25
    
    if visual_analysis.get("equipment_quality") == "premium":
        if declared_data.get("declared_monthly_revenue", 0) < 50000:
            discrepancies.append({
                "type": "equipment_mismatch",
                "severity": "MEDIUM",
                "description": "Premium equipment observed but low declared income"
            })
            risk_score += 15
    
    for flag in visual_analysis.get("red_flags", []):
        discrepancies.append({
            "type": "visual_red_flag",
            "severity": "MEDIUM",
            "description": flag
        })
        risk_score += 10
    
    legitimacy_score = visual_analysis.get("business_legitimacy_score", 50)
    if legitimacy_score < 30:
        risk_score += 30
    elif legitimacy_score < 50:
        risk_score += 15
    
    if risk_score >= 60:
        overall_assessment = "HIGH RISK - Significant discrepancies between declared data and visual evidence"
    elif risk_score >= 35:
        overall_assessment = "MODERATE RISK - Some inconsistencies require verification"
    else:
        overall_assessment = "LOW RISK - Visual evidence generally consistent with declarations"
    
    return {
        "discrepancies": discrepancies,
        "risk_score": min(100, risk_score),
        "overall_assessment": overall_assessment,
        "visual_legitimacy_score": legitimacy_score,
        "comparison_timestamp": datetime.now().isoformat()
    }


def generate_visual_fraud_report(
    vendor_data: Dict,
    visual_analysis: Dict,
    comparison_result: Dict
) -> str:
    report = f"""## Visual Intelligence Fraud Assessment Report

### Vendor Information
- Name: {vendor_data.get('vendor_name', 'Unknown')}
- Type: {vendor_data.get('vendor_type', 'Unknown')}
- Declared Monthly Revenue: Rs.{vendor_data.get('declared_monthly_revenue', 0):,.0f}

### Visual Analysis Results
- Estimated Stall Size: {visual_analysis.get('estimated_stall_size_sqft', 'N/A')} sq ft
- Visible Inventory Value: Rs.{visual_analysis.get('visible_inventory_value_estimate', 0):,.0f}
- Daily Customer Capacity: {visual_analysis.get('estimated_daily_capacity_customers', 'N/A')}
- Equipment Quality: {visual_analysis.get('equipment_quality', 'Unknown')}
- Hygiene Rating: {visual_analysis.get('hygiene_rating', 'Unknown')}
- Business Legitimacy Score: {visual_analysis.get('business_legitimacy_score', 50)}/100

### Visual Observations
{visual_analysis.get('observations', 'No observations available')}

### Discrepancy Analysis
"""
    
    for discrepancy in comparison_result.get('discrepancies', []):
        report += f"- [{discrepancy['severity']}] {discrepancy['description']}\n"
    
    if not comparison_result.get('discrepancies'):
        report += "- No significant discrepancies identified\n"
    
    report += f"""
### Risk Assessment
- Overall Risk Score: {comparison_result.get('risk_score', 0)}/100
- Assessment: {comparison_result.get('overall_assessment', 'Unknown')}

### Recommendations
{visual_analysis.get('recommendation', 'Standard verification recommended')}

### Red Flags Identified
"""
    
    for flag in visual_analysis.get('red_flags', []):
        report += f"- {flag}\n"
    
    if not visual_analysis.get('red_flags'):
        report += "- No red flags identified\n"
    
    report += f"""
---
*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*This report is based on AI-powered visual analysis and should be verified through physical inspection.*
"""
    
    return report


def analyze_lifestyle_photos(photos_base64: List[str], declared_income: float) -> Dict:
    if not openai_client or not photos_base64:
        return {
            "analysis_successful": False,
            "message": "Lifestyle photo analysis not available"
        }
    
    try:
        content = [
            {
                "type": "text",
                "text": f"""Analyze these photos for lifestyle indicators of the person with declared annual income of Rs.{declared_income:,.0f}.
                
                Assess:
                1. Vehicle(s) visible - estimated value
                2. Property/residence quality
                3. Jewelry or luxury items
                4. Electronic devices
                5. Clothing/accessories quality
                6. Any other wealth indicators
                
                Provide assessment in JSON format:
                {{
                    "vehicles_spotted": [{{"type": "string", "estimated_value": number}}],
                    "property_quality": "basic/standard/premium/luxury",
                    "estimated_property_value": number,
                    "luxury_items_spotted": ["list"],
                    "estimated_total_visible_assets": number,
                    "lifestyle_vs_income_assessment": "consistent/inconsistent/highly_inconsistent",
                    "risk_indicators": ["list"],
                    "estimated_minimum_income_required": number,
                    "income_gap": number
                }}"""
            }
        ]
        
        for photo in photos_base64[:5]:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{photo}"}
            })
        
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert tax fraud investigator analyzing lifestyle photos for income verification."
                },
                {"role": "user", "content": content}
            ],
            max_tokens=1500
        )
        
        result_text = response.choices[0].message.content
        
        try:
            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]
            
            result = json.loads(result_text)
            result["analysis_successful"] = True
            result["declared_income"] = declared_income
            
            if result.get("estimated_minimum_income_required", 0) > declared_income * 1.5:
                result["risk_level"] = "HIGH"
            elif result.get("estimated_minimum_income_required", 0) > declared_income:
                result["risk_level"] = "MODERATE"
            else:
                result["risk_level"] = "LOW"
            
            return result
            
        except json.JSONDecodeError:
            return {
                "analysis_successful": True,
                "raw_analysis": result_text,
                "risk_level": "UNKNOWN"
            }
            
    except Exception as e:
        print(f"Lifestyle photo analysis error: {e}")
        return {
            "analysis_successful": False,
            "message": f"Analysis failed: {str(e)}"
        }
