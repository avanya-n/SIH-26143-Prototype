
import requests
import xml.etree.ElementTree as ET

BASE_URL = (
    "https://sentinel-s1-l1c.s3.amazonaws.com/GRD/2026/12/9/IW/DV/"
    "S1C_IW_GRDH_1SDV_20261209T120032_20261209T120102_"
    "010697_01566A_01D1/"
)

ANNOTATION_FILE = (
    "annotation/"
    "s1c-iw-grd-vv-20261209t120032-20261209t120102-"
    "010697-01566a-001.xml"
)

URL = BASE_URL + ANNOTATION_FILE

print("Downloading Sentinel-1 VV annotation...")

response = requests.get(URL, timeout=120)

print("HTTP Status:", response.status_code)
response.raise_for_status()

root = ET.fromstring(response.content)


def local_name(tag):
    return tag.split("}")[-1]


# Inspect image dimensions and related information
print("\n========== IMAGE INFORMATION ==========")

for element in root.iter():
    if local_name(element.tag) == "imageInformation":
        for child in element:
            print(local_name(child.tag), ":", child.text)


# Extract geolocation grid points
points = []

for element in root.iter():
    if local_name(element.tag) == "geolocationGridPoint":
        point = {}

        for child in element:
            point[local_name(child.tag)] = child.text

        points.append(point)

print("\n========== GEOLOCATION GRID ==========")
print("Total geolocation points:", len(points))

print("\nFirst 5 points:")

for point in points[:5]:
    print(point)

print("\nLast 5 points:")

for point in points[-5:]:
    print(point)

print("\nVV annotation inspection completed.")
