import os
import pickle
import pandas as pd
import numpy as np

# Establish absolute baseline directory configurations for local execution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Ensure structural directories exist safely within the user workspace
os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def check_or_create_datasets():
    """
    Programmatically seeds realistic, detailed news training datasets in CSV format.
    Ensures complete, standalone execution without requiring manual external file setup.
    """
    fake_news_path = os.path.join(DATASETS_DIR, "fake_or_real.csv")
    bias_path = os.path.join(DATASETS_DIR, "political_bias.csv")
    
    # 1. Generate Fake vs Real News Corpus for model training
    if not os.path.exists(fake_news_path):
        fake_real_data = {
            "title": [
                "BREAKING: Leaked Documents Confirm Secret Global Reserve Currency System Switch",
                "Central Bank Stabilizes Prime Lending Rates to Fuel Q3 Manufacturing Output",
                "SYSTEMIC COVERUP: Whistleblower Exposes Massive Corporate Health Data Distortion",
                "Urban Green Coalition Launches Rooftop Solar Greenhouse Network Across District",
                "CONFIDENTIAL MEMO: Technological Monopolies Caught Manipulating Core Exchange Indexes",
                "Tech Infrastructure Giant Deploys Completely Zero-Emission Data Center Network"
            ],
            "text": [
                "Declassified data logs obtained by anonymous networks verify that unelected financial cartels are orchestrating immediate structural collapses to transfer wealth. Mainstream media networks refuse to expose these secret, underground tracking agendas.",
                "The central banking board of governors voted unanimously to maintain baseline interest rate metrics. Leading fiscal forecasters project safe long-term stability and sustainable industrial expansions across consumer markets.",
                "Internal archives smuggled from pharmaceutical syndicates reveal definitive evidence of synthetic data manipulation to hide dangerous research complications. Corporate executives reportedly ordered the shredding of all local digital tracking records.",
                "A volunteer group of community development engineers completed construction on ten high-yield urban agricultural units. The sustainable microgrid program was fully financed using public municipal environmental grants.",
                "Private encrypted logs prove that leading algorithmic technology firms coordinated in secret to inflate equity values and systematically liquidate small retail accounts. Regulators are actively covering up the anomalies.",
                "A major technological infrastructure entity achieved zero-emissions criteria five seasons ahead of schedule. The cloud architecture operates completely on custom localized solar cell collectors and smart fluid hyper-cooling designs."
            ],
            "label": ["FAKE", "REAL", "FAKE", "REAL", "FAKE", "REAL"]
        }
        pd.DataFrame(fake_real_data).to_csv(fake_news_path, index=False)

    # 2. Generate Political Media Bias Corpus for model training
    if not os.path.exists(bias_path):
        bias_data = {
            "text": [
                "We must immediately pass aggressive federal regulations and impose massive clean-energy mandates on corporations to stop billionaire greed from destroying public welfare and systemic social equity structures.",
                "The municipal city planning commission finalized blueprints for an eco-friendly zero-emissions commuter bicycle path running directly parallel to the central transit corridor lines.",
                "The bloated federal state is enforcing highly oppressive tax codes and endless centralized regulatory red tape that systematically paralyzes free-market enterprise and individual merchant initiative.",
                "Progressive independent technology collectives are demanding immediate public oversight measures to democratize corporate database curation and platform content moderation logic.",
                "State public health administrative departments published seasonal wellness guidelines focusing on balanced nutrition frameworks and voluntary preventative treatment distributions.",
                "Aggressively cutting corporate taxes, eliminating arbitrary regulatory interference, and preserving absolute consumer liberty are the only verified paths to revive manufacturing arrays."
            ],
            "bias": ["Left", "Center", "Right", "Left", "Center", "Right"]
        }
        pd.DataFrame(bias_data).to_csv(bias_path, index=False)

def load_news_dataset() -> pd.DataFrame:
    """
    Returns a comprehensive database of professional news articles with predefined categories, 
    sources, and keyword tags to serve as the live recommendation pipeline.
    """
    articles = [
        {
            "id": 1,
            "title": "Legislative Council Approves Historical Multi-Billion Public Renewable Grid Investment",
            "text": "The administration successfully passed a sweeping public infrastructure bill targeting green transformation. Proponents praise the heavy focus on climate equity and social accountability, while opposition blocks challenge the immense public spending parameters.",
            "category": "Environment", "bias": "Left", "bias_score": -0.8, "is_fake": "REAL",
            "source": "State Progressive Chronicle", "keywords": ["climate", "infrastructure", "funding", "equity"]
        },
        {
            "id": 2,
            "title": "How Artificial Carbon Tax Mandates Threaten to Stifle Private Industrial Growth",
            "text": "Independent economic watchdogs warn that heavy-handed environmental penalties create unnecessary operating expenditures for local factories. This regulation drives up retail costs for everyday consumers and damages free-market manufacturing efficiencies.",
            "category": "Environment", "bias": "Right", "bias_score": 0.75, "is_fake": "REAL",
            "source": "Liberty Free Enterprise Post", "keywords": ["regulations", "free market", "efficiency", "inflation"]
        },
        {
            "id": 3,
            "title": "City Development Department Approves Modular Carbon-Capture Urban Buffer System",
            "text": "Urban environmental engineers finalized a program to introduce high-density vegetation zones running parallel to major highways. The project is designed to reach net-neutral urban carbon captures while utilizing an entirely balanced municipal budget framework.",
            "category": "Environment", "bias": "Center", "bias_score": 0.0, "is_fake": "REAL",
            "source": "City Sentinel Daily", "keywords": ["municipal", "carbon offset", "urban forestry", "balanced budget"]
        },
        {
            "id": 4,
            "title": "Oversight Board Demands External Auditing of Proprietary Corporate Curation Models",
            "text": "A newly introduced technology draft bill seeks to compel global social platforms to export their proprietary ranking matrices to open academic review groups. The movement aims to verify algorithmic neutrality and protect data democracy structures.",
            "category": "Technology", "bias": "Left", "bias_score": -0.7, "is_fake": "REAL",
            "source": "Citizen Tech Watchdog", "keywords": ["algorithms", "legislative audit", "fairness", "monopolies"]
        },
        {
            "id": 5,
            "title": "Tech Censorship Crisis: Global Communication Entities Enforce Strict Curation Drifts",
            "text": "Civil liberties legal firms filed class-action lawsuits against major tech executives for implementing coordinated viewpoint curation blocks. Plaintiffs argue that individual freedom of communication must always take precedence over centralized platform rules.",
            "category": "Technology", "bias": "Right", "bias_score": 0.85, "is_fake": "REAL",
            "source": "The Daily Patriot News", "keywords": ["censorship", "speech rights", "viewpoint bans", "liberties"]
        },
        {
            "id": 6,
            "title": "Global Consortium Launches Decentralized Peer-to-Peer Authentication Architecture",
            "text": "An open-source network of engineering teams successfully deployed a communication baseline operating on distributed token parameters. This framework effectively eliminates the need for any centralized corporate database to maintain personal profile metrics.",
            "category": "Technology", "bias": "Center", "bias_score": 0.05, "is_fake": "REAL",
            "source": "Tech Standard Wire", "keywords": ["decentralized", "open source", "validation", "privacy"]
        },
        {
            "id": 7,
            "title": "EXPLOSIVE EXPOSE: Silicon Valley Entities Caught Operating Underground Citizen Tracking Array",
            "text": "An anonymous whistleblower leaked internal source directories highlighting deep connections between platform content filters and dark behavioral tracing software. Mainstream networks are completely burying the logs to shield corporate tech monopolies.",
            "category": "Technology", "bias": "Right", "bias_score": 0.9, "is_fake": "FAKE",
            "source": "Truth Patriot Ledger", "keywords": ["expose", "whistleblower", "hidden filters", "surveillance"]
        },
        {
            "id": 8,
            "title": "Federal Bank Reduces Benchmark Interbank Lending Rate Targets After Inflation Plateaus",
            "text": "The monetary regulatory committee lowered core borrowing margins to ensure structural economic growth and continuous labor absorption. Financial market trackers responded positively, closing with modest index recoveries across core consumer indexes.",
            "category": "Economy", "bias": "Center", "bias_score": 0.0, "is_fake": "REAL",
            "source": "Global Financial Chronicle", "keywords": ["monetary board", "interest rate", "employment", "market index"]
        }
    ]
    return pd.DataFrame(articles)

def save_pickle_model(obj, filename: str):
    """Serializes a fitted model or vectorizer directly into the local models folder."""
    path = os.path.join(MODELS_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle_model(filename: str):
    """Safely retrieves serialized objects from storage; returns None if not yet trained."""
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)