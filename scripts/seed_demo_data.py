from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pyspark.sql import Row

from backend.data.spark_pipeline import clean_and_engineer, create_spark, validate_schema
from backend.rag.chunking import chunk_many
from backend.rag.embeddings import embed_texts
from backend.rag import sqlite_store, vector_store
from backend.core.config import settings


DEMO_RESUMES = [
    {
        "candidate_id": "demo-ai-engineer-001",
        "category": "Data/AI",
        "resume_html": """
        <html><body>
        <h2>Summary</h2><p>Machine learning engineer with 5 years of experience building NLP and analytics platforms.</p>
        <h2>Skills</h2><ul><li>Python</li><li>PySpark</li><li>Machine Learning</li><li>PyTorch</li><li>AWS</li><li>SQL</li></ul>
        <h2>Experience</h2><p>Senior ML Engineer at DataWorks from 2019 to 2024. Built distributed Spark pipelines, model APIs, and vector search systems.</p>
        <h2>Projects</h2><p>Resume ranking platform using embeddings, reranking, and explainable scoring.</p>
        <h2>Education</h2><p>B.Tech Computer Science</p>
        <h2>Certifications</h2><p>AWS Machine Learning Specialty</p>
        </body></html>
        """,
    },
    {
        "candidate_id": "demo-backend-002",
        "category": "Backend Engineering",
        "resume_html": """
        <html><body>
        <h2>Summary</h2><p>Backend engineer focused on APIs, microservices, and database-backed platforms.</p>
        <h2>Skills</h2><ul><li>Python</li><li>FastAPI</li><li>SQL</li><li>Docker</li><li>Kubernetes</li><li>AWS</li></ul>
        <h2>Experience</h2><p>Backend Engineer at CloudApps from 2020 to 2024. Designed scalable APIs, authentication services, and data ingestion workflows.</p>
        <h2>Projects</h2><p>Recruiter analytics API with feedback tracking and dashboard metrics.</p>
        <h2>Education</h2><p>B.E. Information Technology</p>
        <h2>Certifications</h2><p>Certified Kubernetes Application Developer</p>
        </body></html>
        """,
    },
    {
        "candidate_id": "demo-frontend-003",
        "category": "Frontend Engineering",
        "resume_html": """
        <html><body>
        <h2>Summary</h2><p>Frontend engineer with strong product sense and dashboard experience.</p>
        <h2>Skills</h2><ul><li>JavaScript</li><li>ReactJS</li><li>SQL</li><li>FastAPI</li></ul>
        <h2>Experience</h2><p>Frontend Developer at TalentDash from 2021 to 2024. Built recruiter dashboards, filtering workflows, and analytics charts.</p>
        <h2>Projects</h2><p>Candidate ranking UI with explanation panels and recruiter feedback.</p>
        <h2>Education</h2><p>B.Sc. Computer Science</p>
        </body></html>
        """,
    },
]


def main() -> None:
    spark = create_spark()
    df = spark.createDataFrame([Row(**item) for item in DEMO_RESUMES])
    processed = clean_and_engineer(df)
    validate_schema(processed)
    records = [row.asDict(recursive=True) for row in processed.where("is_rejected = false").collect()]
    chunks = chunk_many(records)
    vectors = embed_texts([chunk.text for chunk in chunks])

    store = sqlite_store if settings.db_backend.lower() == "sqlite" else vector_store
    store.upsert_candidates(records)
    store.upsert_chunks(chunks, vectors)
    print(f"Seeded {len(records)} demo candidates and {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
