"""Send one POST: python live_post.py https://YOUR-APP.herokuapp.com."""

import argparse
import json

import requests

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
    parser.add_argument("base_url", help="Base URL of the deployed API")
    args = parser.parse_args()
    url = args.base_url.rstrip("/") + "/predict"
    response = requests.post(url, json=EXAMPLE, timeout=30)
    print(f"POST {url}")
    print(f"Status code: {response.status_code}")
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
