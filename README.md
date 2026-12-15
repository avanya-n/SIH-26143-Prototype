# TerraWatch AI – AI-Based Detection of Marine Oil Spills

## Overview

TerraWatch AI is an AI-assisted marine oil spill monitoring project that combines satellite imagery, deep learning-based image segmentation, geospatial analysis, and AIS vessel data correlation.

The system aims to identify potential oil spill regions from satellite imagery, extract their geographical coordinates, and rank nearby vessel candidates based on spatial and temporal proximity.

## System Workflow

**Satellite Image → Preprocessing → U-Net Segmentation → Spill Coordinates → AIS Correlation → Interactive Dashboard**

## Key Features

- Satellite imagery discovery and acquisition using Sentinel-1 and Sentinel-2 data.
- Image preprocessing for analysis.
- U-Net-based oil spill segmentation using PyTorch.
- Geospatial extraction of detected spill regions and coordinates.
- AIS vessel correlation using distance and time-based scoring.
- Interactive Streamlit dashboard for visualizing results.
- Model evaluation using Dice Score, IoU, Precision, and Recall.

## Technology Stack

- **Programming:** Python
- **Deep Learning:** PyTorch, U-Net
- **Image Processing:** OpenCV, Pillow
- **Geospatial Analysis:** Rasterio, GeoPandas, Shapely
- **Data Analysis:** NumPy, Pandas
- **Visualization:** Matplotlib, Plotly, Folium
- **Dashboard:** Streamlit
- **Satellite Data:** Sentinel-1 and Sentinel-2

## Model Performance

The selected U-Net checkpoint was evaluated on a held-out test set of 22 images.

| Metric | Result |
|---|---:|
| Dice Score | 78.58% |
| IoU | 64.72% |
| Precision | 83.66% |
| Recall | 74.08% |

These results represent evaluation on the project's test dataset, not guaranteed performance on arbitrary satellite imagery.

## AIS Correlation

The correlation engine ranks candidate vessels using distance and time proximity to detected spill regions.

**Important:** The current sample AIS dataset contains simulated vessel information. Correlation scores are demonstration results and do not establish actual vessel responsibility.

## Project Structure

```text
AI-Based-Detection-of-Marine-Oil-Spills/
├── ais/
├── checkpoints/
├── dashboard/
├── data/
│   └── ais/
├── models/
├── preprocessing/
├── training/
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/avanya-n/AI-Based-Detection-of-Marine-Oil-Spills.git
```

2. Enter the project directory:

```bash
cd AI-Based-Detection-of-Marine-Oil-Spills
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate it on Windows:

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

```bash
streamlit run dashboard/app.py
```

## Limitations

- AIS sample data is simulated and must be replaced with verified real AIS data for operational analysis.
- The trained model was evaluated on the project's SAR-derived test dataset.
- Generalization to newly acquired Sentinel imagery requires additional validation.
- Vessel correlation provides candidate rankings, not proof of causation or responsibility.

## Project Purpose

TerraWatch AI demonstrates how artificial intelligence, satellite remote sensing, geospatial processing, and vessel movement analysis can be integrated into a marine environmental monitoring workflow.