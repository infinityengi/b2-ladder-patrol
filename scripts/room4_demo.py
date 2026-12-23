"""Summarize the five-seed CPU rehearsal without weakening its strict check."""
import json
import subprocess
import sys


def main() -> int:
    print("Room-4 CPU rehearsal (modeled; not Isaac Sim or a real robot)", flush=True)
    result = subprocess.run(
        [sys.executable, "-m", "lp_mapping.room4_rehearsal", "--check"],
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        print(result.stdout, end="", file=sys.stderr)
        return result.returncode if result.returncode > 0 else 1
    try:
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        if [row["seed"] for row in rows] != list(range(5)):
            raise ValueError("did not report all five seeds")
        passes = [row["passes"] for row in rows]
        if any(not isinstance(passed, bool) for passed in passes):
            raise ValueError("invalid pass status")
        if result.returncode != int(not all(passes)):
            raise ValueError("check exit code disagrees with reported gates")
        table = [
            f"{row['seed']:>4}  {'PASS' if row['passes'] else 'FAIL':<6}"
            f"{row['elapsed_s']:>10.2f}{row['path_m']:>10.2f}{row['coverage_pct']:>12.2f}"
            f"{row['footprint_contacts']:>10d}{row['longest_veto_stall_s']:>12.2f}  "
            f"{row['terminal_source'] or '-'}"
            for row in rows
        ]
    except (KeyError, TypeError, ValueError) as error:
        print(f"Rehearsal did not complete: {error}", file=sys.stderr)
        print(result.stdout, end="", file=sys.stderr)
        return 1

    print("Seed  Gate   Elapsed s    Path m  Coverage %  Contacts  Veto max s  Terminal reason")
    print(*table, sep="\n")
    print(f"{sum(passes)}/5 seeds passed the rehearsal gates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
