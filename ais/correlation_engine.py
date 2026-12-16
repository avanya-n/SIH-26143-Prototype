
import os
import math
import pandas as pd

# ==========================================
# TERRAWATCH AI - AIS CORRELATION ENGINE
# ==========================================

SPILL_FILE = (
    "results/geospatial/"
    "IMG_07_TILE_001_spill_coordinates.csv"
)

AIS_FILE = "data/ais/sample_ais.csv"

OUTPUT_FILE = "results/geospatial/ais_correlation_results.csv"

# DEMONSTRATION ONLY:
# This is NOT the actual satellite acquisition time.
OBSERVATION_TIME = pd.Timestamp("2026-12-08T12:00:00Z")

MAX_DISTANCE_KM = 20
MAX_TIME_HOURS = 6

DISTANCE_WEIGHT = 0.70
TIME_WEIGHT = 0.30


def haversine(lat1, lon1, lat2, lon2):
    """Calculate great-circle geodesic distance in km between two WGS84 points."""

    earth_radius = 6371.0

    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))

    delta_lat = math.radians(float(lat2) - float(lat1))
    delta_lon = math.radians(float(lon2) - float(lon1))

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(phi1)
        * math.cos(phi2)
        * math.sin(delta_lon / 2) ** 2
    )
    a = min(1.0, max(0.0, a))

    return 2.0 * earth_radius * math.asin(math.sqrt(a))


def calculate_score(
    distance_km,
    time_difference_hours,
    max_distance_km=MAX_DISTANCE_KM,
    max_time_hours=MAX_TIME_HOURS,
):
    """Compute a normalized 0-100 correlation score from spatial and temporal proximity."""
    dist_limit = max(float(max_distance_km), 1e-6)
    time_limit = max(float(max_time_hours), 1e-6)

    distance_score = max(0.0, min(1.0, 1.0 - float(distance_km) / dist_limit))
    time_score = max(0.0, min(1.0, 1.0 - float(time_difference_hours) / time_limit))

    final_score = (
        DISTANCE_WEIGHT * distance_score
        + TIME_WEIGHT * time_score
    ) * 100.0

    return round(final_score, 2)


def main():

    print("=" * 55)
    print("TERRAWATCH AI")
    print("AIS VESSEL CORRELATION ENGINE")
    print("=" * 55)

    spills = pd.read_csv(SPILL_FILE)
    vessels = pd.read_csv(AIS_FILE)

    vessels["Timestamp"] = pd.to_datetime(
        vessels["Timestamp"], utc=True
    )

    results = []

    for _, spill in spills.iterrows():

        for _, vessel in vessels.iterrows():

            distance = haversine(
                spill["Latitude"],
                spill["Longitude"],
                vessel["Latitude"],
                vessel["Longitude"]
            )

            time_difference = abs(
                (vessel["Timestamp"] - OBSERVATION_TIME)
                .total_seconds()
            ) / 3600

            # Ignore candidates outside the configured limits
            if distance > MAX_DISTANCE_KM:
                continue

            if time_difference > MAX_TIME_HOURS:
                continue

            score = calculate_score(
                distance,
                time_difference
            )

            results.append({
                "Spill_Region": int(spill["Region"]),
                "Vessel_MMSI": vessel["MMSI"],
                "Vessel_Name": vessel["Vessel_Name"],
                "Distance_km": round(distance, 3),
                "Time_Difference_hours": round(
                    time_difference, 2
                ),
                "Speed_knots": vessel["Speed_knots"],
                "Course_degrees": vessel["Course_degrees"],
                "Correlation_Score": score,
                "Data_Type": "SIMULATED"
            })

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df = results_df.sort_values(
            ["Spill_Region", "Correlation_Score"],
            ascending=[True, False]
        )

        results_df["Candidate_Rank"] = (
            results_df.groupby("Spill_Region")[
                "Correlation_Score"
            ].rank(method="first", ascending=False).astype(int)
        )

    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\nOBSERVATION TIME:", OBSERVATION_TIME)
    print("DATA TYPE: SIMULATED AIS")
    print("Spill regions:", len(spills))
    print("Sample vessels:", len(vessels))
    print("Candidate matches:", len(results_df))

    if not results_df.empty:

        print("\nRANKED VESSEL CANDIDATES")

        print(
            results_df[
                [
                    "Spill_Region",
                    "Vessel_Name",
                    "Distance_km",
                    "Time_Difference_hours",
                    "Correlation_Score",
                    "Candidate_Rank"
                ]
            ].to_string(index=False)
        )

    print("\nResults saved to:", OUTPUT_FILE)

    print("\nIMPORTANT:")
    print("These are simulated candidates,")
    print("not real vessel attribution results.")

    print("\nCORRELATION COMPLETED")


if __name__ == "__main__":
    main()
