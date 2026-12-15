
import os
import requests

OUTPUT_DIR = "results/satellite"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE_URL = (
    "https://sentinel-s1-l1c.s3.amazonaws.com/GRD/2026/12/9/"
    "IW/DV/S1C_IW_GRDH_1SDV_20261209T120032_20261209T120102_010697_01566A_01D1/"
    "measurement/"
)

BANDS = {
    "VV": BASE_URL + "iw-vv.tiff",
    "VH": BASE_URL + "iw-vh.tiff",
}

def download_band(name, url):
    output_path = os.path.join(
        OUTPUT_DIR, f"sentinel1_{name.lower()}_20261209.tif"
    )
    temporary_path = output_path + ".part"

    print(f"\nDownloading Sentinel-1 {name} band...")

    try:
        response = requests.get(
            url,
            stream=True,
            timeout=(30, 300)
        )
        response.raise_for_status()

        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0

        with open(temporary_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)

                    if total:
                        percent = downloaded / total * 100
                        print(
                            f"\rProgress: {percent:.1f}%",
                            end=""
                        )

        os.replace(temporary_path, output_path)

        print(f"\n{name} download completed!")
        print(f"Saved: {output_path}")
        print(f"Size: {downloaded / (1024 * 1024):.2f} MB")

    except Exception as error:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

        print(f"\n{name} download failed: {error}")
        raise

for band_name, band_url in BANDS.items():
    download_band(band_name, band_url)

print("\n======================================")
print("SENTINEL-1 DOWNLOAD COMPLETED")
print("======================================")
