
import httpx


API_URL = "http://127.0.0.1:8000/predict"


def main():

    payload = {
        "flow_rate": 60.0,
    }

    response = httpx.post(
        API_URL,
        json=payload,
        timeout=10.0,
    )

    response.raise_for_status()

    result = response.json()

    print(result)
    print(result["predicted_fill_time"])


if __name__ == "__main__":
    main()
