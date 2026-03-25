# Data Directory

This project does not store the full raw dataset in GitHub by default.

Why:

- the dataset is publicly downloadable
- many data projects keep raw data out of version control
- the repository stays smaller and easier to review

To recreate the project data locally, run:

```bash
python src/download_data.py
```

The raw dataset will be saved to `data/raw/Telco-Customer-Churn.csv`.
