"""Locust load test for POST /api/v1/score.

Run it through  python -m loadtest.run  (it sets everything up and prints the summary).

Two sets of numbers come out:
  * Locust's own: time the client waited (includes network and HTTP).
  * processing_ms from each response: time inside the app (the project's one latency metric),
    saved to a CSV so exact percentiles can be computed.
"""
import csv
import os
import random
import time
import uuid

from locust import HttpUser, constant_throughput, events, task

API_KEY = os.environ["SENTINELPAY_API_KEY"]
CUSTOMERS = int(os.getenv("LOAD_CUSTOMERS", "100000"))
REPEAT_CUSTOMERS = 200  # a few customers who pay again and again
REPEAT_SHARE = float(os.getenv("LOAD_REPEAT_SHARE", "0.05"))
# Optional stress case: this share of all requests comes from ONE customer (a card-testing attack).
HOT_SHARE = float(os.getenv("LOAD_HOT_SHARE", "0"))
SAMPLES_FILE = os.getenv("LOAD_SAMPLES_FILE", "loadtest/results/processing_ms.csv")

PRODUCTS = ["W", "W", "W", "C", "R", "H", "S"]
CARDS = ["visa", "visa", "mastercard", "mastercard", "american express", "discover"]
EMAILS = ["gmail.com", "gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "outlook.com"]
samples = []  # (seconds since start, processing_ms)
started = time.time()


def payload() -> dict:
    roll = random.random()
    if roll < HOT_SHARE:
        customer = 0
    elif roll < HOT_SHARE + REPEAT_SHARE:
        customer = random.randint(1, REPEAT_CUSTOMERS)  # each repeat customer is about 0.025% of traffic
    else:
        customer = random.randint(REPEAT_CUSTOMERS + 1, CUSTOMERS)  # most customers appear rarely
    body = {
        "transaction_id": uuid.uuid4().hex, "timestamp": int(time.time()), "user_id": f"customer-{customer}",
        "amount": round(random.lognormvariate(4, 1), 2), "product_code": random.choice(PRODUCTS),
        "card_network": random.choice(CARDS), "card_type": random.choice(["debit", "credit"]),
        "email_domain": random.choice(EMAILS), "device_type": random.choice(["desktop", "mobile"]),
        "device_id": f"device-{customer}-{random.randint(0, 2)}",
    }
    if random.random() < 0.6:
        body["billing_zip"] = float(random.choice([204, 299, 315, 325, 330, 441, 496]))
    if random.random() < 0.3:
        body["billing_shipping_distance"] = float(random.choice([0, 3, 12, 101, 1800]))
    return body


class Scorer(HttpUser):
    wait_time = constant_throughput(1)  # one request per second per simulated client

    @task
    def score(self):
        with self.client.post("/api/v1/score", json=payload(), headers={"X-API-Key": API_KEY},
                              name="POST /api/v1/score", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            body = response.json()
            if body["degraded"]:
                response.failure("degraded answer")
                return
            samples.append((time.time() - started, body["processing_ms"]))


@events.test_stop.add_listener
def save_samples(environment, **_):
    with open(SAMPLES_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seconds", "processing_ms"])
        writer.writerows(samples)
