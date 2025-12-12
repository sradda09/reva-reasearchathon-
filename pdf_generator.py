from io import BytesIO
from datetime import datetime
from typing import Dict, Any, Optional

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch, cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


def generate_fraud_report_pdf(
    business_data: Dict,
    analysis_result: Dict,
    business_name: Optional[str] = None
) -> bytes:
    if not REPORTLAB_AVAILABLE:
        return generate_text_report(business_data, analysis_result, business_name).encode('utf-8')
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=1*cm, bottomMargin=1*cm)
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.HexColor('#1E3A5F'),
        spaceAfter=20,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#2E4A6F'),
        spaceBefore=15,
        spaceAfter=10
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        alignment=TA_JUSTIFY
    )
    
    elements = []
    
    elements.append(Paragraph("INCOME TAX DEPARTMENT OF INDIA", title_style))
    elements.append(Paragraph("Tax Fraud Detection System - Analysis Report", heading_style))
    elements.append(Spacer(1, 20))
    
    report_info = [
        ["Report Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Report ID:", f"TFD-{datetime.now().strftime('%Y%m%d%H%M%S')}"],
        ["Business Name:", business_name or "Not Provided"],
        ["Risk Level:", analysis_result.get("risk_level", "Unknown")]
    ]
    
    info_table = Table(report_info, colWidths=[2*inch, 4*inch])
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8EEF5')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 20))
    
    elements.append(Paragraph("RISK ASSESSMENT SUMMARY", heading_style))
    
    risk_color = {
        "LOW": colors.HexColor('#28a745'),
        "MODERATE": colors.HexColor('#ffc107'),
        "HIGH": colors.HexColor('#fd7e14'),
        "VERY HIGH": colors.HexColor('#dc3545'),
        "CRITICAL": colors.HexColor('#721c24')
    }.get(analysis_result.get("risk_level", ""), colors.grey)
    
    summary_data = [
        ["Fraud Probability:", f"{analysis_result.get('fraud_probability', 0):.1f}%"],
        ["Risk Level:", analysis_result.get("risk_level", "Unknown")],
        ["ML Score:", f"{analysis_result.get('ml_score', 0):.1f}%"],
    ]
    
    summary_table = Table(summary_data, colWidths=[2*inch, 4*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8EEF5')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 20))
    
    elements.append(Paragraph("BUSINESS INFORMATION", heading_style))
    
    business_info = [
        ["Business Type:", business_data.get("business_type", "N/A")],
        ["Number of Outlets:", str(business_data.get("num_outlets", "N/A"))],
        ["Total Land Area:", f"{business_data.get('total_land_sqft', 0):,.0f} sq ft"],
        ["Region:", business_data.get("region", "N/A")],
        ["State:", business_data.get("state", "N/A")],
        ["Electricity Usage:", f"{business_data.get('electricity_consumption_kwh', 0):,.0f} kWh"],
        ["Declared Revenue:", f"Rs.{business_data.get('declared_revenue', 0):,.0f}"],
        ["Declared Tax:", f"Rs.{business_data.get('declared_tax_paid', 0):,.0f}"],
        ["Employees:", str(business_data.get("num_employees", "N/A"))],
        ["Years in Operation:", str(business_data.get("years_in_operation", "N/A"))],
    ]
    
    business_table = Table(business_info, colWidths=[2*inch, 4*inch])
    business_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8EEF5')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(business_table)
    elements.append(Spacer(1, 20))
    
    risk_factors = analysis_result.get("risk_factors", [])
    if risk_factors:
        elements.append(Paragraph("IDENTIFIED RISK FACTORS", heading_style))
        
        rf_data = [["Factor", "Severity", "Description"]]
        for rf in risk_factors[:10]:
            rf_data.append([
                rf.get("factor", "N/A"),
                rf.get("severity", "N/A"),
                rf.get("description", "N/A")[:60] + "..." if len(rf.get("description", "")) > 60 else rf.get("description", "N/A")
            ])
        
        rf_table = Table(rf_data, colWidths=[1.5*inch, 1*inch, 3.5*inch])
        rf_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E4A6F')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F5F5F5')]),
        ]))
        elements.append(rf_table)
        elements.append(Spacer(1, 20))
    
    matched_patterns = analysis_result.get("matched_fraud_patterns", [])
    if matched_patterns:
        elements.append(Paragraph("MATCHED FRAUD PATTERNS", heading_style))
        
        for pattern in matched_patterns:
            elements.append(Paragraph(
                f"<b>{pattern.get('type', 'Unknown')}</b> - Score: {pattern.get('score', 0)}%",
                normal_style
            ))
            for indicator in pattern.get("indicators", []):
                elements.append(Paragraph(f"  - {indicator}", normal_style))
        elements.append(Spacer(1, 20))
    
    elements.append(Paragraph("RECOMMENDATION", heading_style))
    recommendation = analysis_result.get("recommendation", "No recommendation available")
    elements.append(Paragraph(recommendation.replace("\n", "<br/>"), normal_style))
    
    elements.append(Spacer(1, 30))
    elements.append(Paragraph(
        "<i>This report is generated by the Tax Fraud Detection System and is intended for official use only. "
        "All findings require verification through proper investigation procedures.</i>",
        ParagraphStyle('Disclaimer', parent=styles['Normal'], fontSize=8, textColor=colors.grey)
    ))
    
    doc.build(elements)
    
    pdf_bytes = buffer.getvalue()
    buffer.close()
    
    return pdf_bytes


def generate_vendor_report_pdf(
    vendor_data: Dict,
    analysis_result: Dict
) -> bytes:
    return generate_enhanced_vendor_report_pdf(vendor_data, analysis_result)


def generate_enhanced_vendor_report_pdf(
    vendor_data: Dict,
    analysis_result: Dict
) -> bytes:
    if not REPORTLAB_AVAILABLE:
        return generate_text_vendor_report(vendor_data, analysis_result).encode('utf-8')
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=1*cm, bottomMargin=1*cm)
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.HexColor('#1E3A5F'),
        spaceAfter=20,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#2E4A6F'),
        spaceBefore=15,
        spaceAfter=10
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        alignment=TA_JUSTIFY
    )
    
    elements = []
    
    elements.append(Paragraph("INCOME TAX DEPARTMENT OF INDIA", title_style))
    elements.append(Paragraph("Enhanced Vendor Assessment Report", heading_style))
    elements.append(Spacer(1, 20))
    
    report_info = [
        ["Report Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Report ID:", f"EVA-{datetime.now().strftime('%Y%m%d%H%M%S')}"],
        ["Vendor Name:", vendor_data.get("vendor_name", "Unknown")],
        ["Vendor Type:", vendor_data.get("vendor_type", "Unknown")],
        ["Risk Level:", analysis_result.get("risk_level", "Unknown")]
    ]
    
    info_table = Table(report_info, colWidths=[2*inch, 4*inch])
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8EEF5')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 20))
    
    elements.append(Paragraph("RISK ASSESSMENT", heading_style))
    
    assessment_data = [
        ["Overall Risk Score:", f"{analysis_result.get('overall_enhanced_score', 0):.1f}%"],
        ["Risk Level:", analysis_result.get("risk_level", "Unknown")],
    ]
    
    assessment_table = Table(assessment_data, colWidths=[2*inch, 4*inch])
    assessment_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8EEF5')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(assessment_table)
    elements.append(Spacer(1, 20))
    
    elements.append(Paragraph("INDICATOR SCORES", heading_style))
    
    scores = analysis_result.get("individual_scores", {})
    if scores:
        scores_data = [["Indicator", "Score", "Risk Level"]]
        for key, value in scores.items():
            risk = "HIGH" if value >= 70 else ("MODERATE" if value >= 40 else "LOW")
            scores_data.append([
                key.replace("_", " ").title(),
                f"{value:.1f}%",
                risk
            ])
        
        scores_table = Table(scores_data, colWidths=[2.5*inch, 1.5*inch, 2*inch])
        scores_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E4A6F')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F5F5F5')]),
        ]))
        elements.append(scores_table)
        elements.append(Spacer(1, 20))
    
    indicators = analysis_result.get("indicators", [])
    if indicators:
        elements.append(Paragraph("KEY RISK INDICATORS", heading_style))
        for indicator in indicators:
            elements.append(Paragraph(f"- {indicator}", normal_style))
        elements.append(Spacer(1, 20))
    
    elements.append(Paragraph("RECOMMENDATION", heading_style))
    recommendation = analysis_result.get("recommendation", "Standard monitoring recommended")
    elements.append(Paragraph(recommendation.replace("\n", "<br/>"), normal_style))
    
    elements.append(Spacer(1, 30))
    elements.append(Paragraph(
        "<i>This report is generated by the Enhanced Vendor Assessment System. "
        "All findings require verification through field investigation.</i>",
        ParagraphStyle('Disclaimer', parent=styles['Normal'], fontSize=8, textColor=colors.grey)
    ))
    
    doc.build(elements)
    
    pdf_bytes = buffer.getvalue()
    buffer.close()
    
    return pdf_bytes


def generate_text_report(business_data: Dict, analysis_result: Dict, business_name: Optional[str]) -> str:
    report = f"""
================================================================================
                    INCOME TAX DEPARTMENT OF INDIA
                Tax Fraud Detection System - Analysis Report
================================================================================

Report Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Report ID: TFD-{datetime.now().strftime('%Y%m%d%H%M%S')}
Business Name: {business_name or 'Not Provided'}

--------------------------------------------------------------------------------
                           RISK ASSESSMENT SUMMARY
--------------------------------------------------------------------------------

Fraud Probability: {analysis_result.get('fraud_probability', 0):.1f}%
Risk Level: {analysis_result.get('risk_level', 'Unknown')}
ML Score: {analysis_result.get('ml_score', 0):.1f}%

--------------------------------------------------------------------------------
                           BUSINESS INFORMATION
--------------------------------------------------------------------------------

Business Type: {business_data.get('business_type', 'N/A')}
Number of Outlets: {business_data.get('num_outlets', 'N/A')}
Total Land Area: {business_data.get('total_land_sqft', 0):,.0f} sq ft
Region: {business_data.get('region', 'N/A')}
State: {business_data.get('state', 'N/A')}
Electricity Usage: {business_data.get('electricity_consumption_kwh', 0):,.0f} kWh
Declared Revenue: Rs.{business_data.get('declared_revenue', 0):,.0f}
Declared Tax: Rs.{business_data.get('declared_tax_paid', 0):,.0f}
Employees: {business_data.get('num_employees', 'N/A')}
Years in Operation: {business_data.get('years_in_operation', 'N/A')}

--------------------------------------------------------------------------------
                              RECOMMENDATION
--------------------------------------------------------------------------------

{analysis_result.get('recommendation', 'No recommendation available')}

================================================================================
This report is for official use only. All findings require verification.
================================================================================
"""
    return report


def generate_text_vendor_report(vendor_data: Dict, analysis_result: Dict) -> str:
    report = f"""
================================================================================
                    INCOME TAX DEPARTMENT OF INDIA
                 Enhanced Vendor Assessment Report
================================================================================

Report Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Report ID: EVA-{datetime.now().strftime('%Y%m%d%H%M%S')}
Vendor Name: {vendor_data.get('vendor_name', 'Unknown')}
Vendor Type: {vendor_data.get('vendor_type', 'Unknown')}

--------------------------------------------------------------------------------
                           RISK ASSESSMENT
--------------------------------------------------------------------------------

Overall Risk Score: {analysis_result.get('overall_enhanced_score', 0):.1f}%
Risk Level: {analysis_result.get('risk_level', 'Unknown')}

--------------------------------------------------------------------------------
                          INDICATOR SCORES
--------------------------------------------------------------------------------
"""
    
    scores = analysis_result.get("individual_scores", {})
    for key, value in scores.items():
        risk = "HIGH" if value >= 70 else ("MODERATE" if value >= 40 else "LOW")
        report += f"{key.replace('_', ' ').title()}: {value:.1f}% ({risk})\n"
    
    report += f"""
--------------------------------------------------------------------------------
                              RECOMMENDATION
--------------------------------------------------------------------------------

{analysis_result.get('recommendation', 'Standard monitoring recommended')}

================================================================================
This report is for official use only. All findings require verification.
================================================================================
"""
    return report
