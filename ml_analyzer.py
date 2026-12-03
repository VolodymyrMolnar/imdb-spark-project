import os
import time
import matplotlib.pyplot as plt
import pyspark.sql.functions as F

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator


def prepare_ml_dataset(df_basics_clean, df_ratings_clean):
    print("\n--- ML ПІДГОТОВКА ДАНИХ (Feature Engineering & Preprocessing) ---")

    df_joined = df_basics_clean.join(df_ratings_clean, on="tconst", how="inner")


    df_filtered = df_joined.filter(
        (F.col("titleType") == "movie") &
        (F.col("startYear").between(1920, 2025)) &
        (F.col("runtimeMinutes").between(40, 300)) &
        (F.col("numVotes") >= 100)
    )

    df_features = (
        df_filtered
        .withColumn("primary_genre", F.split(F.col("genres"), ",").getItem(0))
        .withColumn("genre_count", F.size(F.split(F.col("genres"), ",")))
        .withColumn("title_length", F.length(F.col("primaryTitle")))
        .withColumn("log_votes", F.log1p(F.col("numVotes")))
        .withColumn("is_adult_num", F.col("isAdult").cast("double"))
        .withColumn("reg_label", F.col("averageRating").cast("double"))
        .withColumn("clf_label", F.when(F.col("averageRating") >= 7.0, 1.0).otherwise(0.0))
    )

    genre_indexer = StringIndexer(
        inputCol="primary_genre",
        outputCol="genre_idx",
        handleInvalid="keep"
    )
    genre_encoder = OneHotEncoder(
        inputCols=["genre_idx"],
        outputCols=["genre_vec"],
        handleInvalid="keep"
    )

    numeric_cols = ["startYear", "runtimeMinutes", "log_votes", "genre_count", "title_length", "is_adult_num"]
    assembler = VectorAssembler(
        inputCols=numeric_cols + ["genre_vec"],
        outputCol="raw_features"
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withStd=True,
        withMean=False
    )

    prep_pipeline = Pipeline(stages=[genre_indexer, genre_encoder, assembler, scaler])
    prep_model = prep_pipeline.fit(df_features)
    df_ml = prep_model.transform(df_features).select("features", "reg_label", "clf_label")

    train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)

    train_df.cache()
    test_df.cache()

    print(f"Кількість записів для навчання (Train): {train_df.count()}")
    print(f"Кількість записів для тестування (Test): {test_df.count()}")

    return train_df, test_df


def train_and_evaluate_regression(train_df, test_df):
    print("\n=======================================================")
    print("ЗАДАЧА РЕГРЕСІЇ: Прогноз оцінки фільму (averageRating)")
    print("=======================================================")

    models = {
        "Linear Regression": LinearRegression(
            featuresCol="features", labelCol="reg_label", maxIter=50, regParam=0.1
        ),
        "Random Forest Regressor": RandomForestRegressor(
            featuresCol="features", labelCol="reg_label", numTrees=50, maxDepth=8, maxBins=64, seed=42
        ),
        "GBT Regressor": GBTRegressor(
            featuresCol="features", labelCol="reg_label", maxIter=30, maxDepth=5, maxBins=64, seed=42
        ),
    }

    rmse_eval = RegressionEvaluator(labelCol="reg_label", predictionCol="prediction", metricName="rmse")
    r2_eval = RegressionEvaluator(labelCol="reg_label", predictionCol="prediction", metricName="r2")

    results = []

    for name, model in models.items():
        print(f"Навчання моделі: {name}...")
        start_time = time.time()
        fitted_model = model.fit(train_df)
        train_time = round(time.time() - start_time, 2)

        predictions = fitted_model.transform(test_df)
        rmse = round(rmse_eval.evaluate(predictions), 4)
        r2 = round(r2_eval.evaluate(predictions), 4)

        results.append({
            "model": name,
            "train_time": train_time,
            "rmse": rmse,
            "r2": r2
        })

    print("\n--- ПОРІВНЯННЯ МОДЕЛЕЙ РЕГРЕСІЇ ---")
    print(f"{'Алгоритм':<25} | {'Час (с)':<8} | {'RMSE':<8} | {'R²':<8}")
    print("-" * 58)
    for r in results:
        print(f"{r['model']:<25} | {r['train_time']:<8} | {r['rmse']:<8} | {r['r2']:<8}")

    return results


def train_and_evaluate_classification(train_df, test_df):
    print("\n=======================================================")
    print("ЗАДАЧА КЛАСИФІКАЦІЇ: Високий рейтинг (>= 7.0 vs < 7.0)")
    print("=======================================================")

    models = {
        "Logistic Regression": LogisticRegression(
            featuresCol="features", labelCol="clf_label", maxIter=50, regParam=0.05
        ),
        "Random Forest Classifier": RandomForestClassifier(
            featuresCol="features", labelCol="clf_label", numTrees=50, maxDepth=8, maxBins=64, seed=42
        ),
        "GBT Classifier": GBTClassifier(
            featuresCol="features", labelCol="clf_label", maxIter=30, maxDepth=5, maxBins=64, seed=42
        ),
    }

    acc_eval = MulticlassClassificationEvaluator(labelCol="clf_label", predictionCol="prediction", metricName="accuracy")
    prec_eval = MulticlassClassificationEvaluator(labelCol="clf_label", predictionCol="prediction", metricName="weightedPrecision")
    rec_eval = MulticlassClassificationEvaluator(labelCol="clf_label", predictionCol="prediction", metricName="weightedRecall")
    f1_eval = MulticlassClassificationEvaluator(labelCol="clf_label", predictionCol="prediction", metricName="f1")

    results = []

    for name, model in models.items():
        print(f"Навчання моделі: {name}...")
        start_time = time.time()
        fitted_model = model.fit(train_df)
        train_time = round(time.time() - start_time, 2)

        predictions = fitted_model.transform(test_df)
        acc = round(acc_eval.evaluate(predictions), 4)
        prec = round(prec_eval.evaluate(predictions), 4)
        rec = round(rec_eval.evaluate(predictions), 4)
        f1 = round(f1_eval.evaluate(predictions), 4)

        results.append({
            "model": name,
            "train_time": train_time,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1
        })

    print("\n--- ПОРІВНЯННЯ МОДЕЛЕЙ КЛАСИФІКАЦІЇ ---")
    print(f"{'Алгоритм':<25} | {'Час (с)':<8} | {'Accuracy':<9} | {'Precision':<9} | {'Recall':<8} | {'F1-score':<8}")
    print("-" * 82)
    for r in results:
        print(f"{r['model']:<25} | {r['train_time']:<8} | {r['accuracy']:<9} | {r['precision']:<9} | {r['recall']:<8} | {r['f1']:<8}")

    return results


def plot_ml_comparison(reg_results, clf_results, output_dir="."):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    reg_names = [r["model"] for r in reg_results]
    rmse_vals = [r["rmse"] for r in reg_results]
    r2_vals = [r["r2"] for r in reg_results]

    x = range(len(reg_names))
    width = 0.35
    axes[0].bar([i - width / 2 for i in x], rmse_vals, width, label="RMSE (менше = краще)", color="#e76f51")
    axes[0].bar([i + width / 2 for i in x], r2_vals, width, label="R² (більше = краще)", color="#2a9d8f")
    axes[0].set_title("Порівняння моделей регресії")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(reg_names, rotation=15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.6)
    axes[0].legend()

    clf_names = [r["model"] for r in clf_results]
    acc_vals = [r["accuracy"] for r in clf_results]
    f1_vals = [r["f1"] for r in clf_results]

    x2 = range(len(clf_names))
    axes[1].bar([i - width / 2 for i in x2], acc_vals, width, label="Accuracy", color="#457b9d")
    axes[1].bar([i + width / 2 for i in x2], f1_vals, width, label="F1-score", color="#f4a261")
    axes[1].set_title("Порівняння моделей класифікації")
    axes[1].set_xticks(list(x2))
    axes[1].set_xticklabels(clf_names, rotation=15)
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    save_path = os.path.join(output_dir, "ml_models_comparison.png")
    plt.savefig(save_path)
    plt.close()
    print(f"\nГрафік порівняння моделей збережено: {save_path}")


def run_ml_analysis(df_basics_clean, df_ratings_clean, output_dir="."):
    train_df, test_df = prepare_ml_dataset(df_basics_clean, df_ratings_clean)
    reg_results = train_and_evaluate_regression(train_df, test_df)
    clf_results = train_and_evaluate_classification(train_df, test_df)
    plot_ml_comparison(reg_results, clf_results, output_dir)

    train_df.unpersist()
    test_df.unpersist()