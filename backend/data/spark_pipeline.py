import os
import re
import sys
from typing import Dict, List, Tuple

from pyspark.ml.feature import RegexTokenizer, StopWordsRemover
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from backend.core.config import settings
from backend.data.html_parser import parse_html_resume


SKILL_SYNONYMS = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "pytorch framework": "PyTorch",
    "pytorch": "PyTorch",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "python": "Python",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "sql": "SQL",
    "fastapi": "FastAPI",
}


def create_spark() -> SparkSession:
    python_executable = sys.executable
    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable
    return (
        SparkSession.builder.appName(settings.spark_app_name)
        .master(settings.spark_master)
        .config("spark.pyspark.python", python_executable)
        .config("spark.pyspark.driver.python", python_executable)
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


@F.udf(T.StructType([
    T.StructField("clean_text", T.StringType()),
    T.StructField("sections", T.MapType(T.StringType(), T.StringType())),
    T.StructField("is_malformed_html", T.BooleanType()),
]))
def parse_resume_udf(html: str) -> Tuple[str, Dict[str, str], bool]:
    parsed = parse_html_resume(html)
    return parsed.clean_text, parsed.sections, parsed.is_malformed


@F.udf(T.ArrayType(T.StringType()))
def extract_skills_udf(text: str) -> List[str]:
    if not text:
        return []
    normalized = re.sub(r"[^a-zA-Z0-9+#. ]", " ", text.lower())
    found = []
    for raw, canonical in SKILL_SYNONYMS.items():
        if re.search(rf"\b{re.escape(raw)}\b", normalized):
            found.append(canonical)
    return sorted(set(found))


@F.udf(T.StringType())
def extract_email_udf(text: str) -> str | None:
    if not text:
        return None
    match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    return match.group(0).lower() if match else None


@F.udf(T.StringType())
def extract_phone_udf(text: str) -> str | None:
    if not text:
        return None
    match = re.search(r"(?:\+?\d[\s().-]*){10,}", text)
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(0))
    return digits if 10 <= len(digits) <= 15 else None


@F.udf(T.IntegerType())
def estimate_experience_udf(text: str) -> int:
    if not text:
        return 0
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]
    explicit = re.findall(r"(\d{1,2})\+?\s*(?:years|yrs)\s+(?:of\s+)?experience", text.lower())
    if explicit:
        return max(int(v) for v in explicit)
    if len(years) >= 2:
        return max(0, min(40, max(years) - min(years)))
    return 0


@F.udf(T.StringType())
def infer_role_category_udf(text: str) -> str:
    lowered = (text or "").lower()
    if any(term in lowered for term in ["data scientist", "machine learning", "deep learning"]):
        return "Data/AI"
    if any(term in lowered for term in ["backend", "api", "microservice", "fastapi"]):
        return "Backend Engineering"
    if any(term in lowered for term in ["frontend", "react", "angular", "vue"]):
        return "Frontend Engineering"
    if any(term in lowered for term in ["devops", "kubernetes", "terraform", "cloud"]):
        return "Cloud/DevOps"
    return "General Technology"


@F.udf(T.StringType())
def extract_section_udf(sections: Dict[str, str], name: str) -> str:
    return (sections or {}).get(name, "")


@F.udf(T.ArrayType(T.StringType()))
def extract_certifications_udf(sections: Dict[str, str]) -> List[str]:
    text = (sections or {}).get("certifications", "")
    lines = [line.strip(" -•\t") for line in text.splitlines() if line.strip()]
    return sorted(set(lines[:20]))


@F.udf(T.ArrayType(T.StringType()))
def extract_project_names_udf(sections: Dict[str, str]) -> List[str]:
    text = (sections or {}).get("projects", "")
    names = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" -•\t")
        if 4 <= len(line) <= 90 and not line.endswith("."):
            names.append(line)
    return sorted(set(names[:20]))


@F.udf(T.ArrayType(T.StringType()))
def extract_company_names_udf(text: str) -> List[str]:
    if not text:
        return []
    matches = re.findall(r"\b(?:at|with|for)\s+([A-Z][A-Za-z0-9&., ]{2,40})", text)
    cleaned = [re.sub(r"\s+", " ", item).strip(" ,.") for item in matches]
    return sorted(set(item for item in cleaned if len(item) > 2))[:20]


@F.udf(T.ArrayType(T.StringType()))
def quality_flags_udf(clean_text: str, sections: Dict[str, str], email: str, phone: str, malformed: bool) -> List[str]:
    flags = []
    if not clean_text or len(clean_text.strip()) < 250:
        flags.append("empty_or_too_short")
    if malformed:
        flags.append("malformed_html")
    sections = sections or {}
    for required in ["skills", "experience", "education"]:
        if not sections.get(required):
            flags.append(f"missing_{required}")
    if not email:
        flags.append("missing_or_invalid_email")
    if not phone:
        flags.append("missing_or_invalid_phone")
    return flags


def clean_and_engineer(raw_df: DataFrame) -> DataFrame:
    optional_columns = {
        "source_file": T.StringType(),
        "source_row_number": T.LongType(),
        "dataset_name": T.StringType(),
        "content_hash": T.StringType(),
        "ingestion_run_id": T.StringType(),
    }
    for name, data_type in optional_columns.items():
        if name not in raw_df.columns:
            raw_df = raw_df.withColumn(name, F.lit(None).cast(data_type))

    parsed = raw_df.withColumn("parsed", parse_resume_udf(F.col("resume_html")))
    df = (
        parsed.select(
            "candidate_id",
            "category",
            "source_file",
            "source_row_number",
            "dataset_name",
            "content_hash",
            "ingestion_run_id",
            F.col("parsed.clean_text").alias("clean_text"),
            F.col("parsed.sections").alias("sections"),
            F.col("parsed.is_malformed_html").alias("is_malformed_html"),
        )
        .withColumn("text_lower", F.lower(F.col("clean_text")))
        .withColumn("normalized_text", F.regexp_replace("text_lower", r"[^a-z0-9+#.\s]", " "))
        .withColumn("normalized_text", F.regexp_replace("normalized_text", r"\s+", " "))
        .withColumn("skills", extract_skills_udf("normalized_text"))
        .withColumn("technologies", F.col("skills"))
        .withColumn("email", extract_email_udf("clean_text"))
        .withColumn("phone", extract_phone_udf("clean_text"))
        .withColumn("years_experience", estimate_experience_udf("clean_text"))
        .withColumn("role_category", infer_role_category_udf("clean_text"))
        .withColumn("education", extract_section_udf("sections", F.lit("education")))
        .withColumn("certifications", extract_certifications_udf("sections"))
        .withColumn("project_names", extract_project_names_udf("sections"))
        .withColumn("company_names", extract_company_names_udf("clean_text"))
    )

    tokenizer = RegexTokenizer(inputCol="normalized_text", outputCol="tokens", pattern=r"\W+")
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
    df = remover.transform(tokenizer.transform(df))

    duplicate_window = Window.partitionBy(F.sha2(F.col("normalized_text"), 256)).orderBy(F.col("candidate_id"))
    df = (
        df.withColumn("duplicate_rank", F.row_number().over(duplicate_window))
        .where(F.col("duplicate_rank") == 1)
        .withColumn("quality_flags", quality_flags_udf("clean_text", "sections", "email", "phone", "is_malformed_html"))
        .withColumn("is_rejected", F.size(F.col("quality_flags")) >= 3)
    )
    df.createOrReplaceTempView("processed_resumes")
    return df


def validate_schema(df: DataFrame) -> None:
    required = {
        "candidate_id",
        "clean_text",
        "sections",
        "skills",
        "technologies",
        "education",
        "certifications",
        "project_names",
        "company_names",
        "quality_flags",
        "is_rejected",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Processed DataFrame missing columns: {sorted(missing)}")
