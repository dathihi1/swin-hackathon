"""
Synthetic transaction data generator with embedded fraud patterns.

Generates realistic financial transaction data including:
- Normal user transactions
- Coordinated fraud ring activity
- Account takeover sequences
- Synthetic identity behaviors
"""

import uuid
import random
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Tuple

import numpy as np
import pandas as pd
from faker import Faker

from src.utils.helpers import load_config, setup_logging

logger = setup_logging("data_generator")
fake = Faker()
Faker.seed(42)


@dataclass(frozen=True)
class UserProfile:
    """Immutable user profile with behavioral baseline."""
    user_id: str
    name: str
    email: str
    phone: str
    address: str
    created_at: str
    avg_transaction_amount: float
    typical_merchants: tuple
    typical_hours: tuple
    primary_device: str
    primary_ip: str
    is_fraud_ring: bool = False
    is_synthetic_identity: bool = False
    ring_id: str = ""


def generate_users(config: dict) -> List[UserProfile]:
    """Generate user profiles including normal and fraudulent users."""
    num_users = config["data_generation"]["num_users"]
    ring_size = config["data_generation"]["fraud_ring_size"]
    ato_users = config["data_generation"]["account_takeover_users"]
    synth_users = config["data_generation"]["synthetic_identity_users"]
    seed = config["data_generation"]["seed"]

    np.random.seed(seed)
    random.seed(seed)

    devices = [f"device_{i:04d}" for i in range(num_users * 2)]
    ips = [fake.ipv4() for _ in range(num_users)]
    merchants = [fake.company() for _ in range(200)]

    users = []

    # Normal users
    normal_count = num_users - ring_size - synth_users
    for i in range(normal_count):
        avg_amount = np.random.lognormal(mean=4.5, sigma=1.0)
        typical_hours = tuple(sorted(random.sample(range(8, 22), k=random.randint(4, 8))))
        user = UserProfile(
            user_id=f"user_{i:04d}",
            name=fake.name(),
            email=fake.email(),
            phone=fake.phone_number(),
            address=fake.address().replace("\n", ", "),
            created_at=(datetime.now() - timedelta(days=random.randint(30, 730))).isoformat(),
            avg_transaction_amount=avg_amount,
            typical_merchants=tuple(random.sample(merchants, k=random.randint(5, 15))),
            typical_hours=typical_hours,
            primary_device=devices[i],
            primary_ip=ips[i],
        )
        users.append(user)

    # Fraud ring users (share devices and IPs)
    shared_devices = [f"ring_device_{j}" for j in range(config["data_generation"]["fraud_ring_shared_devices"])]
    shared_ips = [fake.ipv4() for _ in range(config["data_generation"]["fraud_ring_shared_ips"])]
    ring_id = str(uuid.uuid4())[:8]

    for i in range(ring_size):
        idx = normal_count + i
        user = UserProfile(
            user_id=f"user_{idx:04d}",
            name=fake.name(),
            email=fake.email(),
            phone=fake.phone_number(),
            address=fake.address().replace("\n", ", "),
            created_at=(datetime.now() - timedelta(days=random.randint(5, 60))).isoformat(),
            avg_transaction_amount=np.random.lognormal(mean=5.5, sigma=0.5),
            typical_merchants=tuple(random.sample(merchants, k=random.randint(3, 6))),
            typical_hours=tuple(range(0, 24)),
            primary_device=random.choice(shared_devices),
            primary_ip=random.choice(shared_ips),
            is_fraud_ring=True,
            ring_id=ring_id,
        )
        users.append(user)

    # Synthetic identity users
    for i in range(synth_users):
        idx = normal_count + ring_size + i
        user = UserProfile(
            user_id=f"user_{idx:04d}",
            name=fake.name(),
            email=fake.email(),
            phone=fake.phone_number(),
            address=fake.address().replace("\n", ", "),
            created_at=(datetime.now() - timedelta(days=random.randint(90, 365))).isoformat(),
            avg_transaction_amount=50.0,  # starts small, grows
            typical_merchants=tuple(random.sample(merchants, k=3)),
            typical_hours=tuple(range(9, 17)),
            primary_device=f"synth_device_{i}",
            primary_ip=fake.ipv4(),
            is_synthetic_identity=True,
        )
        users.append(user)

    logger.info(
        f"Generated {len(users)} users: {normal_count} normal, "
        f"{ring_size} ring, {synth_users} synthetic"
    )
    return users


def generate_transactions(
    users: List[UserProfile], config: dict
) -> pd.DataFrame:
    """Generate transaction data with embedded fraud patterns."""
    num_transactions = config["data_generation"]["num_transactions"]
    ato_user_count = config["data_generation"]["account_takeover_users"]
    seed = config["data_generation"]["seed"]

    np.random.seed(seed)
    random.seed(seed)

    normal_users = [u for u in users if not u.is_fraud_ring and not u.is_synthetic_identity]
    ring_users = [u for u in users if u.is_fraud_ring]
    synth_users = [u for u in users if u.is_synthetic_identity]

    # Select some normal users for account takeover
    ato_targets = random.sample(normal_users, min(ato_user_count, len(normal_users)))
    ato_target_ids = {u.user_id for u in ato_targets}

    transactions = []
    base_time = datetime.now() - timedelta(days=30)

    # Normal transactions (~85% of total)
    normal_count = int(num_transactions * 0.85)
    for _ in range(normal_count):
        user = random.choice(normal_users)
        ts = base_time + timedelta(
            seconds=random.randint(0, 30 * 24 * 3600)
        )
        hour = random.choice(user.typical_hours)
        ts = ts.replace(hour=hour, minute=random.randint(0, 59))

        amount = max(1.0, np.random.lognormal(
            mean=np.log(user.avg_transaction_amount), sigma=0.5
        ))
        is_international = random.random() < 0.05

        txn = _build_transaction(
            user=user,
            timestamp=ts,
            amount=round(amount, 2),
            is_international=is_international,
            fraud_type="normal",
            device=user.primary_device,
            ip=user.primary_ip,
            session_duration=random.randint(60, 1800),
            login_attempts=1,
        )
        transactions.append(txn)

    # Fraud ring transactions (~5%)
    ring_count = int(num_transactions * 0.05)
    for _ in range(ring_count):
        user = random.choice(ring_users)
        ts = base_time + timedelta(
            seconds=random.randint(0, 30 * 24 * 3600)
        )
        # Ring members transact at unusual hours, high amounts
        hour = random.randint(0, 23)
        ts = ts.replace(hour=hour, minute=random.randint(0, 59))

        amount = max(100.0, np.random.lognormal(mean=7.0, sigma=0.8))

        # Ring members sometimes share devices cross-account
        device = random.choice([user.primary_device, f"ring_device_{random.randint(0, 2)}"])
        ip = random.choice([user.primary_ip, user.primary_ip])  # shared IPs

        txn = _build_transaction(
            user=user,
            timestamp=ts,
            amount=round(amount, 2),
            is_international=random.random() < 0.3,
            fraud_type="fraud_ring",
            device=device,
            ip=ip,
            session_duration=random.randint(10, 120),
            login_attempts=random.randint(1, 2),
        )
        transactions.append(txn)

    # Account takeover transactions (~5%)
    ato_count = int(num_transactions * 0.05)
    for _ in range(ato_count):
        user = random.choice(ato_targets)
        ts = base_time + timedelta(
            seconds=random.randint(15 * 24 * 3600, 30 * 24 * 3600)
        )
        # ATO: unusual hours, new device, high amount, multiple login attempts
        hour = random.choice([1, 2, 3, 4, 23])
        ts = ts.replace(hour=hour, minute=random.randint(0, 59))

        amount = max(500.0, user.avg_transaction_amount * random.uniform(3, 10))

        txn = _build_transaction(
            user=user,
            timestamp=ts,
            amount=round(amount, 2),
            is_international=random.random() < 0.4,
            fraud_type="account_takeover",
            device=f"new_device_{random.randint(1000, 9999)}",
            ip=fake.ipv4(),
            session_duration=random.randint(5, 60),
            login_attempts=random.randint(3, 10),
        )
        transactions.append(txn)

    # Synthetic identity transactions (~5%)
    synth_count = int(num_transactions * 0.05)
    for i in range(synth_count):
        user = random.choice(synth_users)
        # Progressive timeline: starts small, grows over time
        day_offset = int((i / synth_count) * 30)
        ts = base_time + timedelta(days=day_offset, seconds=random.randint(0, 86400))

        # Amount grows over time (bust-out pattern)
        progress = i / synth_count
        if progress < 0.7:
            amount = random.uniform(10, 200)
        elif progress < 0.9:
            amount = random.uniform(200, 2000)
        else:
            amount = random.uniform(2000, 15000)  # bust-out

        txn = _build_transaction(
            user=user,
            timestamp=ts,
            amount=round(amount, 2),
            is_international=random.random() < 0.1,
            fraud_type="synthetic_identity",
            device=user.primary_device,
            ip=user.primary_ip,
            session_duration=random.randint(120, 600),
            login_attempts=1,
        )
        transactions.append(txn)

    df = pd.DataFrame(transactions)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Add derived features
    df = _add_derived_features(df)

    logger.info(
        f"Generated {len(df)} transactions. "
        f"Fraud distribution: {df['fraud_type'].value_counts().to_dict()}"
    )
    return df


def _build_transaction(
    user: UserProfile,
    timestamp: datetime,
    amount: float,
    is_international: bool,
    fraud_type: str,
    device: str,
    ip: str,
    session_duration: int,
    login_attempts: int,
) -> dict:
    """Build a single transaction record."""
    return {
        "transaction_id": str(uuid.uuid4()),
        "user_id": user.user_id,
        "timestamp": timestamp.isoformat(),
        "amount": amount,
        "currency": "USD" if not is_international else random.choice(["EUR", "GBP", "JPY", "CNY"]),
        "merchant": random.choice(user.typical_merchants) if random.random() < 0.7 else fake.company(),
        "is_international": int(is_international),
        "device_id": device,
        "ip_address": ip,
        "session_duration": session_duration,
        "login_attempts": login_attempts,
        "hour_of_day": timestamp.hour,
        "day_of_week": timestamp.weekday(),
        "fraud_type": fraud_type,
        "is_fraud": int(fraud_type != "normal"),
    }


def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add velocity and statistical features."""
    df = df.copy()
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])

    # Per-user rolling features
    features = []
    for user_id, group in df.groupby("user_id"):
        group = group.sort_values("timestamp_dt")

        # Transaction velocity (count in rolling windows)
        group = group.copy()
        group["transaction_velocity_1h"] = (
            group.set_index("timestamp_dt")["amount"]
            .rolling("1h")
            .count()
            .values
        )
        group["transaction_velocity_24h"] = (
            group.set_index("timestamp_dt")["amount"]
            .rolling("24h")
            .count()
            .values
        )

        # Average amount over 7 days
        group["avg_amount_7d"] = (
            group.set_index("timestamp_dt")["amount"]
            .rolling("7D")
            .mean()
            .values
        )

        # Amount deviation from user mean
        user_mean = group["amount"].mean()
        user_std = group["amount"].std()
        if user_std > 0:
            group["amount_deviation"] = (group["amount"] - user_mean) / user_std
        else:
            group["amount_deviation"] = 0.0

        # Unique merchants in 24h (manual rolling since apply fails on strings)
        ts_index = group["timestamp_dt"].values
        merchants_arr = group["merchant"].values
        devices_arr = group["device_id"].values
        unique_merchants = []
        unique_devices = []

        for idx in range(len(group)):
            current_ts = ts_index[idx]
            window_24h = current_ts - np.timedelta64(24, 'h')
            window_7d = current_ts - np.timedelta64(7, 'D')

            mask_24h = ts_index[:idx + 1] >= window_24h
            mask_7d = ts_index[:idx + 1] >= window_7d

            unique_merchants.append(len(set(merchants_arr[:idx + 1][mask_24h])))
            unique_devices.append(len(set(devices_arr[:idx + 1][mask_7d])))

        group["unique_merchants_24h"] = unique_merchants
        group["unique_devices_7d"] = unique_devices

        features.append(group)

    result = pd.concat(features, ignore_index=True)
    result = result.sort_values("timestamp_dt").reset_index(drop=True)

    # Device and IP risk scores (higher for shared/new devices)
    device_counts = result["device_id"].value_counts()
    ip_counts = result["ip_address"].value_counts()

    result["device_risk_score"] = result["device_id"].map(
        lambda d: min(1.0, device_counts.get(d, 1) / 50)
    )
    result["ip_risk_score"] = result["ip_address"].map(
        lambda ip: min(1.0, ip_counts.get(ip, 1) / 50)
    )

    # Fill NaN from rolling windows
    result["login_frequency"] = result.groupby("user_id")["login_attempts"].transform("mean")
    numeric_cols = result.select_dtypes(include=[np.number]).columns
    result[numeric_cols] = result[numeric_cols].fillna(0)

    result = result.drop(columns=["timestamp_dt"])
    return result


def generate_entity_relationships(
    users: List[UserProfile], transactions: pd.DataFrame
) -> List[dict]:
    """Generate entity relationship edges for the graph database."""
    edges = []

    # User -> Device edges
    user_devices = transactions.groupby("user_id")["device_id"].unique()
    for user_id, devices in user_devices.items():
        for device in devices:
            edges.append({
                "source": user_id,
                "target": device,
                "source_type": "user",
                "target_type": "device",
                "relationship": "uses_device",
                "weight": 1.0,
            })

    # User -> IP edges
    user_ips = transactions.groupby("user_id")["ip_address"].unique()
    for user_id, ips in user_ips.items():
        for ip in ips:
            edges.append({
                "source": user_id,
                "target": ip,
                "source_type": "user",
                "target_type": "ip",
                "relationship": "uses_ip",
                "weight": 1.0,
            })

    # User -> Merchant edges (top merchants)
    user_merchants = transactions.groupby(["user_id", "merchant"]).size().reset_index(name="count")
    for _, row in user_merchants.iterrows():
        edges.append({
            "source": row["user_id"],
            "target": row["merchant"],
            "source_type": "user",
            "target_type": "merchant",
            "relationship": "transacts_with",
            "weight": min(1.0, row["count"] / 10),
        })

    # User -> Email edges
    user_map = {u.user_id: u for u in users}
    for user in users:
        edges.append({
            "source": user.user_id,
            "target": user.email,
            "source_type": "user",
            "target_type": "email",
            "relationship": "has_email",
            "weight": 1.0,
        })
        edges.append({
            "source": user.user_id,
            "target": user.phone,
            "source_type": "user",
            "target_type": "phone",
            "relationship": "has_phone",
            "weight": 1.0,
        })

    logger.info(f"Generated {len(edges)} entity relationship edges")
    return edges


def save_generated_data(config: dict = None) -> Tuple[pd.DataFrame, List[UserProfile], List[dict]]:
    """Generate and save all synthetic data. Returns (transactions_df, users, edges)."""
    if config is None:
        config = load_config()

    users = generate_users(config)
    transactions = generate_transactions(users, config)
    edges = generate_entity_relationships(users, transactions)

    output_dir = PROJECT_ROOT / "data" / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)

    transactions.to_csv(output_dir / "transactions.csv", index=False)
    pd.DataFrame([asdict(u) for u in users]).to_csv(output_dir / "users.csv", index=False)
    pd.DataFrame(edges).to_csv(output_dir / "edges.csv", index=False)

    logger.info(f"Saved data to {output_dir}")
    return transactions, users, edges


# Import project root for save path
from src.utils.helpers import PROJECT_ROOT


if __name__ == "__main__":
    save_generated_data()
