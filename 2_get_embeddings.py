import argparse
import asyncio
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openai
import pandas as pd


def local_text_embedding(text: str, dim: int = 32) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    generator = np.random.default_rng(seed)
    return generator.normal(0, 1, size=dim).astype(np.float32)


async def get_embedding_api_async(
    text: str,
    executor: ThreadPoolExecutor,
    semaphore: asyncio.Semaphore,
    model: str,
) -> np.ndarray:
    from ehrgenai.analysis.embeddings import get_embedding

    max_retries = 5
    base_delay = 1

    for attempt in range(max_retries):
        try:
            loop = asyncio.get_running_loop()
            async with semaphore:
                return await loop.run_in_executor(executor, get_embedding, text, model)
        except Exception as exc:
            if isinstance(exc, openai.RateLimitError) and attempt < max_retries - 1:
                await asyncio.sleep(base_delay * (2**attempt))
                continue
            raise


def resolve_mode(mode: str) -> str:
    if mode in {"api", "fallback"}:
        return mode
    has_key = any(
        os.environ.get(key)
        for key in ["VERSA_OPENAI_API_KEY", "VERSA_OPENAI_API_KEY_YICHEN", "AZURE_OPENAI_API_KEY"]
    )
    return "api" if has_key else "fallback"


async def process_embeddings(
    texts: list[str],
    mode: str,
    concurrency: int,
    model: str,
    dim: int,
) -> np.ndarray:
    if mode == "fallback":
        vectors = [local_text_embedding(text, dim=dim) for text in texts]
        return np.stack(vectors)

    executor = ThreadPoolExecutor(max_workers=concurrency)
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(get_embedding_api_async(text, executor, semaphore, model))
        for text in texts
    ]
    vectors = await asyncio.gather(*tasks)
    return np.stack(vectors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate symptom embeddings")
    parser.add_argument("--data_dir", type=str, default="example_data")
    parser.add_argument("--findings_csv", type=str, default="embeddings/findings.csv")
    parser.add_argument("--output_npy", type=str, default="embeddings/embeddings.npy")
    parser.add_argument("--mode", choices=["auto", "api", "fallback"], default="auto")
    parser.add_argument("--embedding_model", type=str, default="text-embedding-3-large-1")
    parser.add_argument("--max_concurrent_requests", type=int, default=32)
    parser.add_argument("--fallback_dim", type=int, default=32)

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    findings_path = data_dir / args.findings_csv
    output_path = data_dir / args.output_npy
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not findings_path.exists():
        raise FileNotFoundError(f"Findings CSV not found: {findings_path}")

    df = pd.read_csv(findings_path)
    if "clean_evidence" not in df.columns:
        raise ValueError("Findings CSV must contain clean_evidence column")

    texts = df["clean_evidence"].fillna("").astype(str).tolist()
    mode = resolve_mode(args.mode)

    vectors = asyncio.run(
        process_embeddings(
            texts=texts,
            mode=mode,
            concurrency=args.max_concurrent_requests,
            model=args.embedding_model,
            dim=args.fallback_dim,
        )
    )

    np.save(output_path, vectors)
    print(f"Mode: {mode}")
    print(f"Saved embeddings to {output_path}")
    print(f"Shape: {vectors.shape}")


if __name__ == "__main__":
    main()
