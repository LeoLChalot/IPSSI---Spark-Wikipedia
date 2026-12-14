import operator
import sys
from pyspark.sql import SparkSession

def main():
    if len(sys.argv) < 2:
        sys.exit("Spark-submit pages_fr.py + YYYYMMDD")

    jour = sys.argv[1]
    input_path = f"/work/data/pageviews/{jour}/pageviews-{jour}-*.gz"

    spark = (
        SparkSession.builder
        .master("spark://spark-master:7077")
        .appName(f"TP_Wikipedia_{jour}")
        .getOrCreate()
    )
    sc = spark.sparkContext
    sc.setLogLevel("WARN")

    # Pipeline Spark
    pages_views_rdd = (
        sc.textFile(input_path) # Read .gz
        .map(lambda line: line.split(" ")) # Split lines into columns
        .filter(lambda cols: len(cols) >= 3) # Be sur each line has at least 3 columns
        .filter(lambda cols: cols[0] in ("fr", "fr.m")) # Filter only French pages (fr and fr.m)
        .filter(lambda cols: cols[1] != "-" and ":" not in cols[1]) # Filter out invalid page names and special pages (containing ':' and '-')
        .map(lambda cols: (cols[1], int(cols[2]))) # Map to (page_name, views)
        .reduceByKey(operator.add) # Aggregate views by page name
        .cache() # Cache the RDD
    )

    # Q1 : Nombre de pages distinctes vues sur les 24 heures
    q1_distinct_pages = pages_views_rdd.count()

    # Q2 : Nombre total de vues sur ces pages
    q2_total_views = pages_views_rdd.values().sum()

    # Q3 : Top 10 des articles les plus vus
    q3_top10 = pages_views_rdd.takeOrdered(10, key=lambda kv: -kv[1])

    # Q4 : Regroupement par nombre de mots du titre (séparés par '_')
    q4_words_views = (
        pages_views_rdd.map(lambda kv: (len(kv[0].split("_")), kv[1]))
        .reduceByKey(operator.add)
        .sortByKey(ascending=True)
        .collect()
    )



    print(f"Réponse aux question pour le jhour {jour}")
    print("==========================================================================")
    print(f"\nQ1: Pages distinctes vues : {q1_distinct_pages:,}")
    print(f"\nQ2: Nombre total de vues  : {q2_total_views:,}")

    print("\nQ3:Top 10 des articles les plus vus :")
    for rank, (page, vues) in enumerate(q3_top10, start=1):
        print(f"  {rank:2d}. {page} ({vues:,} vues)")

    print("\nQ4: Vues totles par nombre de mots dans le titre :")
    for nb_mots, total_vues in q4_words_views:
        print(f"  {nb_mots:2d} mot : {total_vues:,} vues")
    print("==========================================================================")

    spark.stop()


if __name__ == "__main__":
    main()