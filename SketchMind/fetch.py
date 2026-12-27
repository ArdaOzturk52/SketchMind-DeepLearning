from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import requests
from config import CLASSES


def fetch(name):
    path = Path("raw") / (name + ".ndjson")
    if path.exists():
        return
    url = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/" + quote(
        path.name
    )
    with requests.get(url, stream=True, timeout=90) as response:
        response.raise_for_status()
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as out:
            for line in response.iter_lines(65536):
                out.write(line + b"\n")
                if out.tell() >= 6000000:
                    break
        tmp.replace(path)
        print(name, path.stat().st_size, flush=True)


Path("raw").mkdir(exist_ok=True)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, CLASSES))
