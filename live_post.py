"""Send a POST to the deployed API: python live_post.py [base_url]."""

import argparse
import json

import requests

LIVE_API_URL = "https://testapp1jakimek-7ac9980dc78a.herokuapp.com"

EXAMPLE = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base_url", nargs="?", default=LIVE_API_URL,
        help="Base URL of the deployed API (defaults to the live Heroku app)",
    )
    args = parser.parse_args()
    url = args.base_url.rstrip("/") + "/predict"
    response = requests.post(url, json=EXAMPLE, timeout=30)
    print(f"POST {url}")
    print(f"Status code: {response.status_code}")
    response.raise_for_status()
    print("Inference result:")
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
