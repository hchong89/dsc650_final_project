from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

# Create Spark session with Hive support
spark = SparkSession.builder \
    .appName("SleepML_Prediction") \
    .enableHiveSupport() \
    .getOrCreate()

# Load data from Hive
df = spark.sql("""
SELECT
  body_weight,
  brain_weight,
  max_life_span,
  gestation_time,
  predation_index,
  sleep_exposure_index,
  danger_index,
  total_sleep
FROM finalproj.sleepml
""")

# Clean '?' values and cast to double
def clean_double(column):
    return when(col(column) == "?", None).otherwise(col(column)).cast("double")

df_clean = df \
    .withColumn("max_life_span_d", clean_double("max_life_span")) \
    .withColumn("gestation_time_d", clean_double("gestation_time")) \
    .withColumn("total_sleep_d", clean_double("total_sleep")) \
    .dropna()

# Feature columns
features = [
    "body_weight",
    "brain_weight",
    "predation_index",
    "sleep_exposure_index",
    "danger_index",
    "max_life_span_d",
    "gestation_time_d"
]

assembler = VectorAssembler(inputCols=features, outputCol="features")
data = assembler.transform(df_clean).select("features", col("total_sleep_d").alias("label"))

# Train/Test split
train, test = data.randomSplit([0.7, 0.3], seed=42)

# Train Random Forest
rf = RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=50)
model = rf.fit(train)

# Predictions
predictions = model.transform(test)

# Evaluate
rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse").evaluate(predictions)
r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2").evaluate(predictions)

print("===== MODEL EVALUATION =====")
print("RMSE:", rmse)
print("R2:", r2)

spark.stop()
