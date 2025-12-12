import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

BUSINESS_TYPES = [
    "Small Shop",
    "Mega Mart",
    "MNC (Multinational Corporation)",
    "Office/Corporate",
    "Rental Business",
    "Service Provider",
    "Manufacturing",
    "E-commerce",
    "Restaurant/Food Service",
    "Healthcare/Medical",
    "Educational Institution",
    "Real Estate Developer",
    "Import/Export Trading",
    "Jewelry/Gold Business",
    "Construction Company",
    "IT Service Firm",
    "Street Vendor - Food",
    "Street Vendor - Goods",
    "Small Hawker/Peddler",
    "Roadside Stall",
    "Mobile Vendor",
    "Kiosk/Booth",
    "Small Dhaba",
    "Pan/Cigarette Shop",
    "Fruit/Vegetable Vendor",
    "Tea Stall"
]

SMALL_VENDOR_TYPES = [
    "Street Vendor - Food",
    "Street Vendor - Goods", 
    "Small Hawker/Peddler",
    "Roadside Stall",
    "Mobile Vendor",
    "Kiosk/Booth",
    "Small Dhaba",
    "Pan/Cigarette Shop",
    "Fruit/Vegetable Vendor",
    "Tea Stall"
]

ENHANCED_VENDOR_INDICATORS = {
    "name": {
        "description": "Vendor name for tracking and identification",
        "type": "string",
        "required": True
    },
    "age_range": {
        "description": "Vendor age range - 81% of fraudulent vendors are in 21-50 range",
        "type": "range",
        "risk_ranges": {
            "21-30": 0.85,
            "31-40": 0.80,
            "41-50": 0.75,
            "51-60": 0.40,
            "60+": 0.25,
            "<21": 0.30
        }
    },
    "monthly_income_history": {
        "description": "List of 2-3 months income for volatility tracking",
        "type": "list",
        "volatility_threshold": 0.30
    },
    "family_size": {
        "description": "Number of family members - more members = higher expenses expected",
        "type": "integer",
        "risk_scoring": {
            1: 0.2,
            2: 0.3,
            3: 0.4,
            4: 0.5,
            5: 0.6,
            "6+": 0.7
        }
    },
    "shop_location_type": {
        "description": "High-traffic areas like food streets, railway stations = higher risk",
        "type": "categorical",
        "categories": [
            "Food Street",
            "Railway Station",
            "Bus Stand",
            "Market Area",
            "Mall Vicinity",
            "Residential Area",
            "Industrial Zone",
            "Highway",
            "Temple/Religious Site",
            "College/University Area"
        ]
    },
    "customer_density_score": {
        "description": "1-10 scale based on location foot traffic",
        "type": "integer",
        "range": (1, 10),
        "high_risk_threshold": 7
    },
    "previous_loans": {
        "description": "Cleared/no loans = suspicious wealth vs pending = legitimate hardship",
        "type": "categorical",
        "status_types": ["no_loans", "cleared_all", "pending", "defaulted"]
    },
    "electricity_usage_kwh": {
        "description": "Factory-level usage for small stall = red flag",
        "type": "float",
        "normal_range": (0, 100),
        "suspicious_threshold": 200
    },
    "migration_distance_km": {
        "description": ">200km from native village = potential hiding from authorities",
        "type": "float",
        "risk_brackets": {
            "local": (0, 50),
            "regional": (50, 200),
            "distant": (200, 500),
            "very_distant": (500, float('inf'))
        }
    },
    "income_pattern_trend": {
        "description": "Overall income pattern trend - sudden increases or erratic patterns = fraud risk",
        "type": "categorical",
        "categories": ["stable", "gradually_increasing", "gradually_decreasing", "sudden_spike", "erratic", "seasonal"],
        "risk_scoring": {
            "stable": 10,
            "gradually_increasing": 20,
            "gradually_decreasing": 30,
            "seasonal": 25,
            "sudden_spike": 80,
            "erratic": 85
        }
    }
}

INCOME_PATTERN_TYPES = [
    {"pattern": "stable", "risk_score": 10, "description": "Consistent income over months - normal business"},
    {"pattern": "gradually_increasing", "risk_score": 20, "description": "Slow growth - legitimate business expansion"},
    {"pattern": "gradually_decreasing", "risk_score": 30, "description": "Declining income - business struggles"},
    {"pattern": "seasonal", "risk_score": 25, "description": "Predictable seasonal variations - normal for certain vendors"},
    {"pattern": "sudden_spike", "risk_score": 80, "description": "Sudden large income increase - suspicious cash injection"},
    {"pattern": "erratic", "risk_score": 85, "description": "Unpredictable wild swings - money laundering indicator"}
]

AGE_RISK_SCORING = {
    "under_21": {"min": 0, "max": 20, "risk_score": 30, "description": "Very young - unusual for established vendor"},
    "21_to_30": {"min": 21, "max": 30, "risk_score": 85, "description": "High fraud risk age bracket - 81% of fraudulent vendors"},
    "31_to_40": {"min": 31, "max": 40, "risk_score": 80, "description": "High fraud risk age bracket"},
    "41_to_50": {"min": 41, "max": 50, "risk_score": 75, "description": "Moderate-high fraud risk"},
    "51_to_60": {"min": 51, "max": 60, "risk_score": 40, "description": "Lower fraud risk - established vendor"},
    "above_60": {"min": 61, "max": 100, "risk_score": 25, "description": "Lowest fraud risk - long-term legitimate vendor"}
}

LOAN_STATUS_TYPES = [
    {"status": "no_loans", "risk_score": 60, "description": "No loan history - suspicious for vendor with assets"},
    {"status": "cleared_all", "risk_score": 70, "description": "All loans cleared - may indicate unexplained income source"},
    {"status": "pending", "risk_score": 20, "description": "Pending loans - indicates normal financial struggle"},
    {"status": "defaulted", "risk_score": 40, "description": "Defaulted loans - financial stress indicator"}
]

LOCATION_DENSITY_TYPES = {
    "Food Street": {"customer_density": 9, "cash_intensity": "very_high", "risk_multiplier": 1.3},
    "Railway Station": {"customer_density": 10, "cash_intensity": "very_high", "risk_multiplier": 1.4},
    "Bus Stand": {"customer_density": 8, "cash_intensity": "high", "risk_multiplier": 1.2},
    "Market Area": {"customer_density": 8, "cash_intensity": "high", "risk_multiplier": 1.2},
    "Mall Vicinity": {"customer_density": 7, "cash_intensity": "medium", "risk_multiplier": 1.1},
    "Residential Area": {"customer_density": 4, "cash_intensity": "low", "risk_multiplier": 0.8},
    "Industrial Zone": {"customer_density": 5, "cash_intensity": "medium", "risk_multiplier": 0.9},
    "Highway": {"customer_density": 6, "cash_intensity": "high", "risk_multiplier": 1.1},
    "Temple/Religious Site": {"customer_density": 7, "cash_intensity": "high", "risk_multiplier": 1.15},
    "College/University Area": {"customer_density": 6, "cash_intensity": "medium", "risk_multiplier": 1.0}
}

MIGRATION_DISTANCE_BRACKETS = {
    "local": {
        "range_km": (0, 50),
        "risk_score": 10,
        "description": "Local vendor - low migration risk"
    },
    "regional": {
        "range_km": (50, 200),
        "risk_score": 30,
        "description": "Regional migration - moderate risk"
    },
    "distant": {
        "range_km": (200, 500),
        "risk_score": 60,
        "description": "Distant migration - may be avoiding local authorities"
    },
    "very_distant": {
        "range_km": (500, float('inf')),
        "risk_score": 85,
        "description": "Very distant migration - high risk of hiding identity"
    }
}

BUSINESS_BENCHMARKS = {
    "Small Shop": {
        "outlets_range": (1, 5),
        "land_sqft_per_outlet": (200, 2000),
        "electricity_kwh_per_sqft": (5, 15),
        "revenue_per_sqft": (500, 3000),
        "employees_per_outlet": (1, 10),
        "expected_tax_rate": (0.15, 0.25)
    },
    "Mega Mart": {
        "outlets_range": (1, 50),
        "land_sqft_per_outlet": (20000, 100000),
        "electricity_kwh_per_sqft": (10, 25),
        "revenue_per_sqft": (1000, 5000),
        "employees_per_outlet": (50, 300),
        "expected_tax_rate": (0.20, 0.30)
    },
    "MNC (Multinational Corporation)": {
        "outlets_range": (5, 100),
        "land_sqft_per_outlet": (5000, 50000),
        "electricity_kwh_per_sqft": (8, 20),
        "revenue_per_sqft": (2000, 10000),
        "employees_per_outlet": (20, 200),
        "expected_tax_rate": (0.22, 0.35)
    },
    "Office/Corporate": {
        "outlets_range": (1, 20),
        "land_sqft_per_outlet": (1000, 20000),
        "electricity_kwh_per_sqft": (6, 15),
        "revenue_per_sqft": (1500, 8000),
        "employees_per_outlet": (10, 100),
        "expected_tax_rate": (0.20, 0.32)
    },
    "Rental Business": {
        "outlets_range": (1, 50),
        "land_sqft_per_outlet": (500, 10000),
        "electricity_kwh_per_sqft": (2, 8),
        "revenue_per_sqft": (200, 1500),
        "employees_per_outlet": (1, 5),
        "expected_tax_rate": (0.15, 0.28)
    },
    "Service Provider": {
        "outlets_range": (1, 30),
        "land_sqft_per_outlet": (500, 5000),
        "electricity_kwh_per_sqft": (5, 12),
        "revenue_per_sqft": (1000, 6000),
        "employees_per_outlet": (5, 50),
        "expected_tax_rate": (0.18, 0.30)
    },
    "Manufacturing": {
        "outlets_range": (1, 20),
        "land_sqft_per_outlet": (10000, 200000),
        "electricity_kwh_per_sqft": (20, 80),
        "revenue_per_sqft": (500, 3000),
        "employees_per_outlet": (50, 500),
        "expected_tax_rate": (0.20, 0.32)
    },
    "E-commerce": {
        "outlets_range": (1, 10),
        "land_sqft_per_outlet": (1000, 50000),
        "electricity_kwh_per_sqft": (15, 40),
        "revenue_per_sqft": (5000, 20000),
        "employees_per_outlet": (10, 200),
        "expected_tax_rate": (0.18, 0.28)
    },
    "Restaurant/Food Service": {
        "outlets_range": (1, 100),
        "land_sqft_per_outlet": (500, 5000),
        "electricity_kwh_per_sqft": (25, 60),
        "revenue_per_sqft": (800, 4000),
        "employees_per_outlet": (5, 30),
        "expected_tax_rate": (0.15, 0.25)
    },
    "Healthcare/Medical": {
        "outlets_range": (1, 50),
        "land_sqft_per_outlet": (1000, 30000),
        "electricity_kwh_per_sqft": (15, 35),
        "revenue_per_sqft": (2000, 15000),
        "employees_per_outlet": (10, 100),
        "expected_tax_rate": (0.18, 0.30)
    },
    "Educational Institution": {
        "outlets_range": (1, 20),
        "land_sqft_per_outlet": (5000, 100000),
        "electricity_kwh_per_sqft": (8, 20),
        "revenue_per_sqft": (500, 2000),
        "employees_per_outlet": (20, 200),
        "expected_tax_rate": (0.0, 0.15)
    },
    "Real Estate Developer": {
        "outlets_range": (1, 10),
        "land_sqft_per_outlet": (50000, 500000),
        "electricity_kwh_per_sqft": (2, 10),
        "revenue_per_sqft": (1000, 5000),
        "employees_per_outlet": (10, 100),
        "expected_tax_rate": (0.20, 0.35)
    },
    "Import/Export Trading": {
        "outlets_range": (1, 5),
        "land_sqft_per_outlet": (2000, 20000),
        "electricity_kwh_per_sqft": (5, 15),
        "revenue_per_sqft": (2000, 15000),
        "employees_per_outlet": (5, 50),
        "expected_tax_rate": (0.18, 0.30)
    },
    "Jewelry/Gold Business": {
        "outlets_range": (1, 20),
        "land_sqft_per_outlet": (500, 5000),
        "electricity_kwh_per_sqft": (8, 20),
        "revenue_per_sqft": (5000, 50000),
        "employees_per_outlet": (3, 20),
        "expected_tax_rate": (0.15, 0.28)
    },
    "Construction Company": {
        "outlets_range": (1, 10),
        "land_sqft_per_outlet": (5000, 50000),
        "electricity_kwh_per_sqft": (10, 30),
        "revenue_per_sqft": (1000, 5000),
        "employees_per_outlet": (20, 200),
        "expected_tax_rate": (0.18, 0.30)
    },
    "IT Service Firm": {
        "outlets_range": (1, 30),
        "land_sqft_per_outlet": (1000, 20000),
        "electricity_kwh_per_sqft": (10, 25),
        "revenue_per_sqft": (3000, 15000),
        "employees_per_outlet": (20, 300),
        "expected_tax_rate": (0.20, 0.32)
    },
    "Street Vendor - Food": {
        "outlets_range": (1, 3),
        "land_sqft_per_outlet": (20, 100),
        "electricity_kwh_per_sqft": (0, 5),
        "revenue_per_sqft": (5000, 30000),
        "employees_per_outlet": (1, 3),
        "expected_tax_rate": (0.0, 0.10),
        "daily_revenue_range": (500, 5000),
        "typical_stock_value": (2000, 20000),
        "cash_percentage": (90, 100)
    },
    "Street Vendor - Goods": {
        "outlets_range": (1, 5),
        "land_sqft_per_outlet": (30, 200),
        "electricity_kwh_per_sqft": (0, 3),
        "revenue_per_sqft": (3000, 20000),
        "employees_per_outlet": (1, 4),
        "expected_tax_rate": (0.0, 0.10),
        "daily_revenue_range": (1000, 15000),
        "typical_stock_value": (10000, 200000),
        "cash_percentage": (80, 100)
    },
    "Small Hawker/Peddler": {
        "outlets_range": (1, 1),
        "land_sqft_per_outlet": (0, 20),
        "electricity_kwh_per_sqft": (0, 0),
        "revenue_per_sqft": (0, 0),
        "employees_per_outlet": (1, 2),
        "expected_tax_rate": (0.0, 0.05),
        "daily_revenue_range": (200, 2000),
        "typical_stock_value": (500, 10000),
        "cash_percentage": (100, 100)
    },
    "Roadside Stall": {
        "outlets_range": (1, 3),
        "land_sqft_per_outlet": (50, 300),
        "electricity_kwh_per_sqft": (2, 10),
        "revenue_per_sqft": (2000, 15000),
        "employees_per_outlet": (1, 5),
        "expected_tax_rate": (0.0, 0.12),
        "daily_revenue_range": (1000, 10000),
        "typical_stock_value": (5000, 50000),
        "cash_percentage": (85, 100)
    },
    "Mobile Vendor": {
        "outlets_range": (1, 1),
        "land_sqft_per_outlet": (0, 50),
        "electricity_kwh_per_sqft": (0, 0),
        "revenue_per_sqft": (0, 0),
        "employees_per_outlet": (1, 2),
        "expected_tax_rate": (0.0, 0.05),
        "daily_revenue_range": (300, 3000),
        "typical_stock_value": (1000, 15000),
        "cash_percentage": (95, 100)
    },
    "Kiosk/Booth": {
        "outlets_range": (1, 5),
        "land_sqft_per_outlet": (30, 150),
        "electricity_kwh_per_sqft": (5, 20),
        "revenue_per_sqft": (3000, 25000),
        "employees_per_outlet": (1, 3),
        "expected_tax_rate": (0.05, 0.15),
        "daily_revenue_range": (2000, 20000),
        "typical_stock_value": (10000, 100000),
        "cash_percentage": (70, 95)
    },
    "Small Dhaba": {
        "outlets_range": (1, 3),
        "land_sqft_per_outlet": (200, 1000),
        "electricity_kwh_per_sqft": (15, 40),
        "revenue_per_sqft": (1000, 5000),
        "employees_per_outlet": (3, 10),
        "expected_tax_rate": (0.05, 0.15),
        "daily_revenue_range": (3000, 25000),
        "typical_stock_value": (10000, 50000),
        "cash_percentage": (80, 100)
    },
    "Pan/Cigarette Shop": {
        "outlets_range": (1, 5),
        "land_sqft_per_outlet": (20, 100),
        "electricity_kwh_per_sqft": (3, 10),
        "revenue_per_sqft": (8000, 50000),
        "employees_per_outlet": (1, 2),
        "expected_tax_rate": (0.05, 0.15),
        "daily_revenue_range": (2000, 15000),
        "typical_stock_value": (20000, 150000),
        "cash_percentage": (90, 100)
    },
    "Fruit/Vegetable Vendor": {
        "outlets_range": (1, 3),
        "land_sqft_per_outlet": (30, 200),
        "electricity_kwh_per_sqft": (0, 5),
        "revenue_per_sqft": (2000, 15000),
        "employees_per_outlet": (1, 3),
        "expected_tax_rate": (0.0, 0.08),
        "daily_revenue_range": (1000, 8000),
        "typical_stock_value": (5000, 30000),
        "cash_percentage": (95, 100)
    },
    "Tea Stall": {
        "outlets_range": (1, 5),
        "land_sqft_per_outlet": (30, 150),
        "electricity_kwh_per_sqft": (10, 30),
        "revenue_per_sqft": (3000, 20000),
        "employees_per_outlet": (1, 4),
        "expected_tax_rate": (0.0, 0.10),
        "daily_revenue_range": (1000, 8000),
        "typical_stock_value": (3000, 20000),
        "cash_percentage": (90, 100)
    }
}

LAND_RATES_BY_REGION = {
    "Metro City - Prime (Mumbai, Delhi)": (25000, 100000),
    "Metro City - Prime (Bangalore, Chennai)": (15000, 50000),
    "Metro City - Suburban": (8000, 25000),
    "Tier-2 City - Prime": (5000, 15000),
    "Tier-2 City - Suburban": (2000, 8000),
    "Tier-3 City": (1000, 5000),
    "Rural/Industrial Zone": (500, 3000),
    "Special Economic Zone": (3000, 12000),
    "IT Park/Tech Hub": (8000, 25000),
    "Street/Footpath Location": (0, 500),
    "Market Area - Wholesale": (3000, 15000),
    "Railway Station Area": (2000, 10000),
    "Bus Stand Area": (1500, 8000),
    "Industrial Zone - Rural/Industrial Zone": (500, 3000)
}

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Delhi NCR", "Delhi", "Chandigarh"
]

TYCOON_CONNECTION_LEVELS = [
    "None",
    "Distant/Indirect",
    "Business Associate",
    "Close Business Partner",
    "Family/Direct Relationship"
]

LIFESTYLE_INDICATORS = {
    "vehicle_types": [
        "None",
        "Two-wheeler (Basic)",
        "Two-wheeler (Premium)",
        "Four-wheeler (Economy)",
        "Four-wheeler (Mid-range)",
        "Four-wheeler (Luxury)",
        "Multiple Vehicles"
    ],
    "property_ownership": [
        "Rented (Basic)",
        "Rented (Premium)",
        "Owned (1 Property)",
        "Owned (Multiple Properties)",
        "Owned (Premium/Luxury)"
    ],
    "education_expense": [
        "Government School",
        "Private School (Budget)",
        "Private School (Mid-tier)",
        "Private School (Premium)",
        "International School",
        "Abroad Education"
    ],
    "travel_patterns": [
        "Local Only",
        "Occasional Domestic",
        "Frequent Domestic",
        "Occasional International",
        "Frequent International",
        "Luxury Travel"
    ],
    "jewelry_purchases": [
        "None/Minimal",
        "Occasional (Below 1L)",
        "Regular (1-5L/year)",
        "Frequent (5-20L/year)",
        "Heavy (Above 20L/year)"
    ],
    "mobile_devices": [
        "Basic Phone",
        "Budget Smartphone",
        "Mid-range Smartphone",
        "Premium Smartphone",
        "Multiple Premium Devices"
    ]
}

SMALL_VENDOR_FRAUD_PATTERNS = {
    "front_operation": {
        "name": "Front Operation",
        "description": "Small vendor serving as front for larger cash operations",
        "key_indicators": [
            "High-value transactions relative to visible stock",
            "Frequent large cash exchanges",
            "Connections to larger businesses",
            "Disproportionate lifestyle",
            "Multiple UPI/payment accounts"
        ],
        "risk_weight": 0.9
    },
    "cash_layering": {
        "name": "Cash Layering Point",
        "description": "Using small vendors to layer cash from illegal activities",
        "key_indicators": [
            "Unusual deposit patterns",
            "Multiple bank accounts",
            "Cash deposits in different locations",
            "Connected to known launderers",
            "Round figure transactions"
        ],
        "risk_weight": 0.95
    },
    "turnover_inflation": {
        "name": "Turnover Inflation",
        "description": "Inflating turnover to launder money or get loans",
        "key_indicators": [
            "GST returns higher than visible capacity",
            "Bank deposits exceed stock capacity",
            "Claiming expenses without supporting staff",
            "High-value invoices from unverifiable suppliers"
        ],
        "risk_weight": 0.85
    },
    "benami_network_node": {
        "name": "Benami Network Node",
        "description": "Part of a larger benami property/business network",
        "key_indicators": [
            "Vendor owns properties inconsistent with business",
            "Multiple licenses/registrations in family names",
            "Business location owned by third party",
            "Unexplained asset accumulation"
        ],
        "risk_weight": 0.88
    },
    "gold_hawala": {
        "name": "Gold/Hawala Conduit",
        "description": "Using vendor business for gold or hawala transactions",
        "key_indicators": [
            "Jewelry shop connections",
            "Frequent travel to border regions",
            "Cash-heavy with minimal inventory",
            "International connections in calls/transactions"
        ],
        "risk_weight": 0.92
    }
}

MAJOR_INDIAN_FRAUD_CASES = [
    {
        "name": "Sahara India Pariwar",
        "year": 2014,
        "amount_crore": 24000,
        "fraud_type": "cash_hoarding",
        "detection_method": "IT raids seized cash, jewelry, and incriminating documents",
        "key_indicators": ["massive undisclosed cash", "hidden assets", "multiple shell entities"],
        "description": "Massive undisclosed cash and assets discovered through Income Tax raids"
    },
    {
        "name": "Satyam Balajee Group",
        "year": 2025,
        "amount_crore": 500,
        "fraud_type": "shell_company",
        "detection_method": "Real-time surveillance and financial intelligence tracking",
        "key_indicators": ["shell firms", "fake transactions", "under-reporting"],
        "description": "Shell companies used for fake transactions and under-reporting income"
    },
    {
        "name": "Nationwide Bogus Deductions Scam",
        "year": 2025,
        "amount_crore": 1000,
        "fraud_type": "bogus_deductions",
        "detection_method": "AI-based cross-verification of ITR claims",
        "key_indicators": ["fake HRA claims", "fabricated medical expenses", "inflated refunds"],
        "description": "Organized fake deduction claims across multiple taxpayers"
    },
    {
        "name": "Nirav Modi - PNB Fraud",
        "year": 2018,
        "amount_crore": 14000,
        "fraud_type": "money_laundering",
        "detection_method": "Bank reconciliation and SWIFT message audit",
        "key_indicators": ["unauthorized LoUs", "circular trading", "offshore accounts"],
        "description": "Massive bank fraud using Letters of Undertaking"
    },
    {
        "name": "Kolkata Shell Company Network",
        "year": 2018,
        "amount_crore": 17500,
        "fraud_type": "shell_company",
        "detection_method": "Cross-verification of company registrations",
        "key_indicators": ["common directors", "shared addresses", "paper transactions"],
        "description": "Network of shell companies for money laundering"
    }
]

FRAUD_TYPES = {
    "shell_company": {
        "name": "Shell Company Network",
        "description": "Paper companies used for round-tripping and money laundering",
        "risk_weight": 0.9
    },
    "money_laundering": {
        "name": "Money Laundering",
        "description": "Converting black money to white through various mechanisms",
        "risk_weight": 0.95
    },
    "black_money": {
        "name": "Black Money/Cash Hoarding",
        "description": "Unreported income and undisclosed assets",
        "risk_weight": 0.85
    },
    "circular_trading": {
        "name": "Circular Trading",
        "description": "Fake transactions to inflate turnover",
        "risk_weight": 0.88
    },
    "benami_property": {
        "name": "Benami Property",
        "description": "Properties held in others' names to evade tax",
        "risk_weight": 0.82
    },
    "bogus_deductions": {
        "name": "Bogus Deductions",
        "description": "Fake claims for tax deductions",
        "risk_weight": 0.75
    },
    "cash_hoarding": {
        "name": "Cash Hoarding",
        "description": "Large undeclared cash holdings",
        "risk_weight": 0.80
    }
}


def calculate_expected_metrics(business_type: str, num_outlets: int, total_land_sqft: float, region: str) -> Dict:
    benchmarks = BUSINESS_BENCHMARKS.get(business_type, BUSINESS_BENCHMARKS["Small Shop"])
    land_rate_range = LAND_RATES_BY_REGION.get(region, (1000, 10000))
    
    expected_electricity = total_land_sqft * np.mean(benchmarks["electricity_kwh_per_sqft"])
    expected_revenue = total_land_sqft * np.mean(benchmarks["revenue_per_sqft"])
    expected_employees = num_outlets * np.mean(benchmarks["employees_per_outlet"])
    expected_tax = expected_revenue * np.mean(benchmarks["expected_tax_rate"])
    expected_land_rate = np.mean(land_rate_range)
    
    return {
        "expected_electricity": expected_electricity,
        "expected_revenue": expected_revenue,
        "expected_employees": expected_employees,
        "expected_tax": expected_tax,
        "expected_land_rate": expected_land_rate,
        "benchmarks": benchmarks,
        "land_rate_range": land_rate_range
    }


def get_similar_fraud_cases(fraud_type: str, amount: float = None) -> List[Dict]:
    similar = []
    for case in MAJOR_INDIAN_FRAUD_CASES:
        if case["fraud_type"] == fraud_type:
            similar.append(case)
    return similar[:3]


def generate_sample_dataset(n_samples: int = 500) -> pd.DataFrame:
    np.random.seed(42)
    
    data = []
    for i in range(n_samples):
        business_type = np.random.choice(BUSINESS_TYPES)
        benchmarks = BUSINESS_BENCHMARKS.get(business_type, BUSINESS_BENCHMARKS["Small Shop"])
        
        num_outlets = np.random.randint(benchmarks["outlets_range"][0], benchmarks["outlets_range"][1] + 1)
        land_per_outlet = np.random.uniform(benchmarks["land_sqft_per_outlet"][0], benchmarks["land_sqft_per_outlet"][1])
        total_land_sqft = num_outlets * land_per_outlet
        
        region = np.random.choice(list(LAND_RATES_BY_REGION.keys()))
        land_rate_range = LAND_RATES_BY_REGION[region]
        land_rate = np.random.uniform(land_rate_range[0], land_rate_range[1])
        
        elec_per_sqft = np.random.uniform(benchmarks["electricity_kwh_per_sqft"][0], benchmarks["electricity_kwh_per_sqft"][1])
        electricity = total_land_sqft * elec_per_sqft
        
        rev_per_sqft = np.random.uniform(benchmarks["revenue_per_sqft"][0], benchmarks["revenue_per_sqft"][1])
        revenue = total_land_sqft * rev_per_sqft
        
        emp_per_outlet = np.random.uniform(benchmarks["employees_per_outlet"][0], benchmarks["employees_per_outlet"][1])
        employees = int(num_outlets * emp_per_outlet)
        
        tax_rate = np.random.uniform(benchmarks["expected_tax_rate"][0], benchmarks["expected_tax_rate"][1])
        tax_paid = revenue * tax_rate
        
        is_listed = np.random.random() < 0.1
        market_cap = revenue * np.random.uniform(2, 10) if is_listed else 0
        
        tycoon_level = np.random.choice(TYCOON_CONNECTION_LEVELS)
        years = np.random.randint(1, 50)
        
        is_fraudulent = np.random.random() < 0.2
        
        if is_fraudulent:
            fraud_type = np.random.choice(["under_report", "over_expense", "shell", "layering"])
            if fraud_type == "under_report":
                revenue *= np.random.uniform(0.3, 0.6)
                tax_paid *= np.random.uniform(0.1, 0.3)
            elif fraud_type == "over_expense":
                electricity *= np.random.uniform(0.2, 0.4)
                employees = int(employees * np.random.uniform(0.2, 0.4))
            elif fraud_type == "shell":
                electricity *= np.random.uniform(0.05, 0.15)
                employees = np.random.randint(1, 5)
            elif fraud_type == "layering":
                revenue *= np.random.uniform(3, 8)
        
        data.append({
            "business_type": business_type,
            "num_outlets": num_outlets,
            "total_land_sqft": total_land_sqft,
            "region": region,
            "land_rate_per_sqft": land_rate,
            "electricity_consumption_kwh": electricity,
            "declared_revenue": revenue,
            "declared_tax_paid": tax_paid,
            "num_employees": employees,
            "is_stock_listed": is_listed,
            "stock_market_cap": market_cap,
            "tycoon_connection_level": tycoon_level,
            "years_in_operation": years,
            "is_fraudulent": is_fraudulent
        })
    
    return pd.DataFrame(data)
