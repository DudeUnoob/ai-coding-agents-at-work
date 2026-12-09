# AI Coding Agents at Work

Damodar Kamani · Aaban Ehsan · Aayan Ehsan · Arav Bazar

How do professional developers' experiences with AI coding tools and agents relate to their
perceived productivity? We compare the 2025 and 2026 Stack Overflow Developer Surveys.

## Data

Official archive: <https://github.com/StackExchange/Survey/tree/main/packages/archive> (ODbL 1.0).
The CSVs are stored with Git LFS, so download them from `media.githubusercontent.com`:

```sh
mkdir -p data/2025 data/2026
curl -L -o data/2025/results.csv https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive/2025/results.csv
curl -L -o data/2026/survey_results_public.csv https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive/2026/survey_results_public.csv
```

| Year | Rows | Professional devs | Answered AI section | Rated productivity |
|------|-----:|------------------:|--------------------:|-------------------:|
| 2025 | 49,191 | 37,467 | 26,045 | 10,223 |
| 2026 | 30,903 | 20,220 | 11,803 | 8,804 |

## Preprocessing

- Kept only professional developers
- Matched the 2025 and 2026 AI questions by hand, since most got renamed (only `AIComplex` stayed the same)
- 2025 benefit = agrees AI agents increased their productivity
- 2026 benefit = rates AI useful or very useful for writing code
- Split multi-select answers into yes/no columns
- Set work experience over 50 years to missing
- Skipped `AIToolCount` because someone answered 10^15

## Methods

We used Mann–Whitney U, chi-square, Cramér's V and Spearman to compare years and check how trust, experience and company size relate to benefit. Then we fit a logistic regression for each year and checked it on a 20% test set against just guessing "yes" every time.

## Reproduce

```sh
pip install -r requirements.txt
python analysis.py data          # run from this folder; writes results.json (every number in the report), ~5 s
# or open analysis.ipynb and run all cells (same code, same output)
```

## Repository contents

| File | What it is |
|---|---|
| `analysis.py` | Full pipeline: load both years, filter, harmonize, run every test and model, write `results.json` |
| `analysis.ipynb` | The same analysis as a notebook, one section per step, outputs saved |
| `results.json` | Every number reported in the slides and report |
| `requirements.txt` | Python dependencies |
| `slides/AI Coding Agents.pptx` | Final presentation, with speaker notes |

The survey CSVs are not committed (about 260 MB); download them with the commands above.

## Limitations

Self-reported perceptions rather than measured output; question wording changed between years;
the sample is Stack Overflow's audience, and there is heavy dropout before the 2026 AI section;
the data is cross-sectional; and the survey records no employer names, so organization size
stands in for company-level comparisons.
