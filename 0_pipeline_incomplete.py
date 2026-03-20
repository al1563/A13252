import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path

import pandas as pd


def keyword_verify(note_text: str) -> dict:
    lower_text = note_text.lower()
    return {
        "manual_codes": any(token in lower_text for token in ["icd", "dsm", "code"]),
        "clinical_findings": any(token in lower_text for token in ["finding", "decline", "disorientation", "apathy", "behavior"]),
        "measurements": any(token in lower_text for token in ["score", "mmse", "test", "exam"]),
        "medications": any(token in lower_text for token in ["medication", "dose", "mg", "donepezil", "memantine"]),
        "medical_history": any(token in lower_text for token in ["history", "family", "prior", "caregiver"]),
    }


def verify_with_api(note_text: str, client) -> dict:
    from ehrgenai.analysis.models import RelevantNote
    from ehrgenai.core.config import get_model_config_verify
    from ehrgenai.analysis.clinical import create_system_prompt

    model_config = get_model_config_verify()
    prompt = (
        f"Given the following EHR note:\n'''{note_text}'''\n\n"
        "Please determine if it contains any meaningful information regarding:\n"
        "1. Manual codes (ICD, DSM)\n"
        "2. Clinical findings\n"
        "3. Measurements (tests, exams)\n"
        "4. Medications\n"
        "5. Medical history\n\n"
        "Return JSON booleans for keys: manual_codes, clinical_findings, measurements, medications, medical_history."
    )

    completion = client.beta.chat.completions.parse(
        model=model_config["model"],
        messages=[
            {"role": "system", "content": create_system_prompt()},
            {"role": "user", "content": prompt},
        ],
        response_format=RelevantNote,
    )
    parsed = json.loads(completion.choices[0].message.content)
    return parsed


def resolve_mode(mode: str, api_key: str | None) -> str:
    if mode in {"api", "fallback"}:
        return mode
    return "api" if api_key else "fallback"


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed EHR note verification pipeline")
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--total_workers", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=24)
    parser.add_argument("--api_key_env", type=str, default="VERSA_OPENAI_API_KEY")
    parser.add_argument("--mode", choices=["auto", "api", "fallback"], default="auto")
    parser.add_argument("--data_dir", type=str, default="example_data")
    parser.add_argument("--input_csv", type=str, default="notes.csv")

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    input_csv = data_dir / args.input_csv
    output_dir = data_dir / "notes_verify"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"Input file not found: {input_csv}")

    api_key = os.environ.get(args.api_key_env)
    active_mode = resolve_mode(args.mode, api_key)

    client = None
    if active_mode == "api":
        from openai import AzureOpenAI

        api_version = os.environ.get("VERSA_API_VERSION")
        endpoint = os.environ.get("VERSA_RESOURCE_ENDPOINT")
        if not api_key or not api_version or not endpoint:
            raise ValueError("API mode requires API key, VERSA_API_VERSION, and VERSA_RESOURCE_ENDPOINT")
        client = AzureOpenAI(api_key=api_key, api_version=api_version, azure_endpoint=endpoint)

    final_csv = output_dir / f"notes_verify_worker_{args.worker_id}.csv"
    partial_csv = output_dir / f"notes_verify_worker_{args.worker_id}_partial.csv"

    df = pd.read_csv(input_csv)
    if "deid_note_key" not in df.columns or "note_text" not in df.columns:
        raise ValueError("Input notes CSV must contain deid_note_key and note_text columns")

    total_rows = len(df)
    chunk_size = max(1, total_rows // args.total_workers)
    start = args.worker_id * chunk_size
    end = total_rows if args.worker_id == args.total_workers - 1 else min(total_rows, start + chunk_size)
    df_worker = df.iloc[start:end].copy().reset_index(drop=True)

    existing_results = []
    processed_keys = set()
    if partial_csv.exists():
        partial_df = pd.read_csv(partial_csv)
        existing_results = partial_df.to_dict("records")
        if "deid_note_key" in partial_df.columns:
            processed_keys = set(partial_df["deid_note_key"].tolist())

    df_pending = df_worker[~df_worker["deid_note_key"].isin(processed_keys)].copy().reset_index(drop=True)

    print(f"Worker {args.worker_id + 1}/{args.total_workers} mode={active_mode} pending={len(df_pending)}")

    def process_row(index: int, row: pd.Series) -> dict:
        started = time.time()
        note_key = row["deid_note_key"]
        note_text = str(row["note_text"])
        try:
            if active_mode == "api":
                result_payload = verify_with_api(note_text, client)
            else:
                result_payload = keyword_verify(note_text)
            return {
                "index": index,
                "deid_note_key": note_key,
                "result": result_payload,
                "processing_time": time.time() - started,
                "worker_id": args.worker_id,
                "mode": active_mode,
            }
        except Exception as exc:
            return {
                "index": index,
                "deid_note_key": note_key,
                "error": str(exc),
                "processing_time": time.time() - started,
                "worker_id": args.worker_id,
                "mode": active_mode,
            }

    new_results = []
    save_every = 200

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(process_row, idx, row): idx
            for idx, (_, row) in enumerate(df_pending.iterrows())
        }
        for done_count, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            new_results.append(future.result())
            if done_count % save_every == 0:
                snapshot = pd.DataFrame(existing_results + new_results)
                snapshot.to_csv(partial_csv, index=False)

    results_df = pd.DataFrame(existing_results + new_results)
    results_df.to_csv(final_csv, index=False)
    results_df.to_csv(partial_csv, index=False)

    print(f"Saved {len(results_df)} rows to {final_csv}")


if __name__ == "__main__":
    main()
