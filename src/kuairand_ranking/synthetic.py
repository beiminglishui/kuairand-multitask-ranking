"""Small independent random labels for pipeline checks, with no planted treatment effect."""

import csv
import random
from datetime import date, timedelta
from pathlib import Path


def generate(folder: Path, users: int = 12, seed: int = 422) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    def save(name, header, rows):
        with (folder / name).open("x", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(rows)

    save(
        "video_features_basic_27k.csv",
        "video_id author_id tag",
        [(i, i % 11 if i % 19 else "", f"{i % 7},{i % 13}" if i % 9 else "") for i in range(85)],
    )
    streams = [[], [], []]
    for u in range(users):
        for d in range(31):
            if u == 0 and d < 24:
                continue
            day = date(2022, 4, 8) + timedelta(days=d)
            for j in range(rng.randint(1, 3 + u % 8)):
                t = ((day - date(1970, 1, 1)).days * 24 - 8) * 3600000 + (max(0, j - 1) * 3200000)
                rand = int(d >= 14 and rng.random() < 0.13)
                streams[2 if rand else int(d >= 14)].append(
                    [
                        u,
                        rng.randrange(85),
                        day.strftime("%Y%m%d"),
                        t,
                        rng.randrange(2),
                        int(rng.random() < 0.07) if rng.random() > 0.05 else "",
                        int(rng.random() < 0.35) if rng.random() > 0.04 else "",
                        rand,
                        rng.randrange(5),
                        rng.randrange(30000),
                    ]
                )
    header = "user_id video_id date time_ms is_click is_like long_view is_rand tab play_time_ms"
    for name, rows in zip(
        ["standard_4_08_to_4_21", "standard_4_22_to_5_08", "random_4_22_to_5_08"], streams
    ):
        rng.shuffle(rows)
        save(f"log_{name}_27k.csv", header, rows)
