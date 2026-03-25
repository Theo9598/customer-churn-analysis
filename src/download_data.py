from pathlib import Path

import requests


DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "data" / "raw" / "Telco-Customer-Churn.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(DATA_URL, timeout=30)
    response.raise_for_status()
    output_path.write_bytes(response.content)

    print(f"Downloaded dataset to: {output_path}")


if __name__ == "__main__":
    main()
