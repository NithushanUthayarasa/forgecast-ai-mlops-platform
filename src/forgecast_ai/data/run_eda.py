"""CLI entrypoint to run V1 dataset inspection, quality checks, and EDA figures."""

import json
from pathlib import Path

from forgecast_ai.data.eda import compute_eda_summary, generate_eda_figures
from forgecast_ai.data.inspection import inspect_dataset
from forgecast_ai.data.loader import PROJECT_ROOT, load_raw_dataset


def main() -> None:
    """Load raw dataset, run inspection & EDA, and save figures to docs/eda/figures/."""
    df = load_raw_dataset()
    inspection = inspect_dataset(df)
    eda_summary = compute_eda_summary(df)
    figures_dir = PROJECT_ROOT / "docs" / "eda" / "figures"
    saved_figures = generate_eda_figures(df, figures_dir)

    report = {
        "inspection": inspection,
        "eda_summary": eda_summary,
        "generated_figures": [str(Path(p).relative_to(PROJECT_ROOT)) for p in saved_figures],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
