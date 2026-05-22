from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    IntegerType,
    MapType,
    StringType,
    StructField,
    StructType,
)


RAW_RESUME_SCHEMA = StructType(
    [
        StructField("candidate_id", StringType(), False),
        StructField("resume_html", StringType(), True),
        StructField("category", StringType(), True),
    ]
)

PROCESSED_RESUME_SCHEMA = StructType(
    [
        StructField("candidate_id", StringType(), False),
        StructField("clean_text", StringType(), True),
        StructField("sections", MapType(StringType(), StringType()), True),
        StructField("skills", ArrayType(StringType()), True),
        StructField("technologies", ArrayType(StringType()), True),
        StructField("email", StringType(), True),
        StructField("phone", StringType(), True),
        StructField("years_experience", IntegerType(), True),
        StructField("role_category", StringType(), True),
        StructField("education", StringType(), True),
        StructField("certifications", ArrayType(StringType()), True),
        StructField("project_names", ArrayType(StringType()), True),
        StructField("company_names", ArrayType(StringType()), True),
        StructField("quality_flags", ArrayType(StringType()), True),
        StructField("is_rejected", BooleanType(), True),
    ]
)
