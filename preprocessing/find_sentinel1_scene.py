
import requests
from datetime import datetime, timezone, timedelta

API_URL = "https://earth-search.aws.element84.com/v1/search"

BBOX = [-92.1512, 19.6374, -92.0073, 19.7453]

end_date = datetime.now(timezone.utc)
start_date = end_date - timedelta(days=30)

payload = {
    "collections": ["sentinel-1-grd"],
    "bbox": BBOX,
    "datetime": (
        start_date.strftime("%Y-%m-%dT%H:%M:%SZ")
        + "/"
        + end_date.strftime("%Y-%m-%dT%H:%M:%SZ")
    ),
    "limit": 20
}

response = requests.post(
    API_URL,
    json=payload,
    timeout=60
)

response.raise_for_status()

items = response.json().get("features", [])

items.sort(
    key=lambda x: x["properties"].get("datetime", ""),
    reverse=True
)

print("=" * 60)
print("TERRAWATCH AI - SENTINEL-1 SCENE SEARCH")
print("=" * 60)

if not items:
    print("No Sentinel-1 scenes found.")
else:
    for index, item in enumerate(items[:10], start=1):

        print(f"\nSCENE {index}")
        print("ID:", item["id"])
        print(
            "Date:",
            item["properties"].get("datetime")
        )

        print("Available assets:")

        for name, asset in item.get("assets", {}).items():

            print("Asset:", name)
            print("Type:", asset.get("type"))
            print("URL:", asset.get("href", "")[:180])
