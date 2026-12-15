
import requests
from datetime import datetime, timezone

API_URL = "https://earth-search.aws.element84.com/v1/search"

# Your existing TerraWatch AI test region
# [minimum longitude, minimum latitude,
#  maximum longitude, maximum latitude]
TEST_BBOX = [
    -92.1512,
    19.6374,
    -92.0073,
    19.7453
]

START_DATE = "2025-01-01T00:00:00Z"
END_DATE = datetime.now(timezone.utc).strftime(
    "%Y-%m-%dT%H:%M:%SZ"
)


def search_satellite(collection):

    payload = {
        "collections": [collection],
        "bbox": TEST_BBOX,
        "datetime": f"{START_DATE}/{END_DATE}",
        "limit": 5
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    return response.json().get("features", [])


def show_results(collection):

    print("\n" + "=" * 60)
    print("COLLECTION:", collection)
    print("=" * 60)

    try:
        items = search_satellite(collection)

        if not items:
            print("No satellite scenes found for this region/date.")
            return

        for index, item in enumerate(items, start=1):

            print(f"\nScene {index}")
            print("ID:", item.get("id"))
            print(
                "Date:",
                item.get("properties", {}).get("datetime")
            )

            print("Available assets:")

            for key, asset in item.get("assets", {}).items():

                print(
                    " -",
                    key,
                    "|",
                    asset.get("type"),
                    "|",
                    asset.get("href", "")[:100]
                )

    except requests.RequestException as error:

        print("Satellite search failed:", error)


if __name__ == "__main__":

    show_results("sentinel-1-grd")
    show_results("sentinel-2-l2a")
