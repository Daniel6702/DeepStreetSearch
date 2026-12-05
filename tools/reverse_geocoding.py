import argparse
from pathlib import Path

from config import DATASET_PATH
import pandas as pd
import reverse_geocoder as rg
import pycountry
import pycountry_convert as pc
import country_converter as coco

def cc_to_country_name(cc_code):
    try:
        return pycountry.countries.get(alpha_2=cc_code).name
    except AttributeError:
        return "Unknown"

def cc_to_continent(cc_code):
    try:
        continent_code = pc.country_alpha2_to_continent_code(cc_code)
        continent_map = {
            "AF": "Africa", "AS": "Asia", "EU": "Europe",
            "NA": "North America", "SA": "South America",
            "OC": "Oceania", "AN": "Antarctica",
        }
        return continent_map.get(continent_code, "Unknown")
    except KeyError:
        return "Unknown"

def main():
    parser = argparse.ArgumentParser(description="Generate geographic context for panorama descriptions")
    parser.add_argument("--dataset", type=Path, default=Path(DATASET_PATH) / "world")
    parser.add_argument("--input", type=Path, help="Override metadata_full.csv")
    parser.add_argument("--output", type=Path, help="Override metadata_geocoded.csv")
    args = parser.parse_args()
    csv_path = args.input or args.dataset / "metadata_full.csv"
    output_path = args.output or args.dataset / "metadata_geocoded.csv"

    df = pd.read_csv(
        csv_path,
        usecols=["panoid", "pano_lat", "pano_lon", "image_path"]
    )

    df = df.dropna(subset=["pano_lat", "pano_lon"])
    df = df[df["pano_lat"].between(-90, 90) & df["pano_lon"].between(-180, 180)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No valid coordinates in {csv_path}")

    coords = list(zip(df["pano_lat"], df["pano_lon"]))
    results = rg.search(coords)

    geo_df = pd.DataFrame(results)
    df["admin1"] = geo_df["admin1"]

    # Country name and continent (cached lookups for speed)
    unique_ccs = geo_df["cc"].unique()
    name_map = {c: cc_to_country_name(c) for c in unique_ccs}
    continent_map = {c: cc_to_continent(c) for c in unique_ccs}
    df["country"] = geo_df["cc"].map(name_map)

    # Sub-region, e.g. "Northern Europe", "Western Asia" (UN M49 geoscheme)
    converter = coco.CountryConverter()
    subregion_map = {c: converter.convert(names=c, src="ISO2", to="UNregion") for c in unique_ccs}
    df["subregion"] = geo_df["cc"].map(subregion_map)

    df["continent"] = geo_df["cc"].map(continent_map)



    # Keep panorama IDs and generated geographic context.
    df = df.drop(columns=["pano_lat", "pano_lon", "image_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Done. Processed {len(df)} rows.")

if __name__ == "__main__":
    main()
